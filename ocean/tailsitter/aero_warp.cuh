// ts_aero (plant.h) with one warp per airframe: lanes split the strips, the
// panels and the lattice matvecs (coalesced over the transposed matrices);
// scratch in shared memory; F and M summed across lanes.  The math is
// ts_aero's line for line -- keep the two in step.
#pragma once

#define TS_WS TS_NS_MAX
#define TS_WP (TS_NS_MAX * TS_NC_MAX)

struct WarpAero {
    float vp[TS_WP][3], rhs[TS_WP], gam[TS_WP];
    float un[TS_WS], wn[TS_WS], vs[TS_WS], v2[TS_WS], vn[TS_WS], a_q[TS_WS], washx[TS_WS], rev[TS_WS];
    float alpha[TS_WS], clmax[TS_WS], vfl[TS_WS], a_s[TS_WS], g2a[TS_WS], shift[TS_WS], kf[TS_WS];
    float flap_m[TS_WS], flap_cd[TS_WS], d_eff[TS_WS], sde[TS_WS], cde[TS_WS];
    float gam0[TS_WS], a2d[TS_WS], dal[TS_WS], vdal[TS_WS], a_ind[TS_WS];
};

__device__ static inline float ts_wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ static void ts_aero_warp(const TSModel *m, const real vel[3], const real om[3], const real elev[2],
                                    const real thr[2], real F[3], real M[3], int lane, WarpAero *w) {
    int ns = m->ns, nc = m->nc, np = m->np;
    real rho = m->rho;
    real disk = 0.25f * TS_PI * m->prop_diameter * m->prop_diameter;
    for (int i = lane; i < ns; i += 32) {
        real v[3];
        ts_cross(om, m->r_c4[i], v);
        v[0] += vel[0]; v[1] += vel[1]; v[2] += vel[2];
        real thrust = m->right[i] > 0.5f ? thr[0] : thr[1];
        real hv = 0.5f * v[0];
        real tpos = thrust > 0 ? thrust : 0.0f;
        real wash = -hv + sqrtf(hv * hv + tpos / (2.0f * rho * disk));
        w->washx[i] = m->in_wash[i] * m->slipstream_dev * 2.0f * wash;
        v[0] += w->washx[i];
        real un = ts_dot(v, m->c_hat[i]), wn = ts_dot(v, m->n_hat[i]);
        w->un[i] = un; w->wn[i] = wn;
        w->vs[i] = ts_dot(v, m->s_hat[i]);
        w->v2[i] = un * un + wn * wn;
        real vn = sqrtf(w->v2[i]);
        w->vn[i] = vn;
        int rev = un < 0.0f;
        w->rev[i] = rev;
        real arm[3] = {-0.5f * m->chord[i], 0.0f, 0.0f}, dv[3];
        ts_cross(om, arm, dv);
        w->a_q[i] = rev ? 0.0f : ts_dot(dv, m->n_hat[i]) / (vn > 0.5f ? vn : 0.5f);
    }
    __syncwarp();
    for (int k = lane; k < np; k += 32) {
        real c[3];
        ts_cross(om, m->P[k], c);
        w->vp[k][0] = vel[0] + c[0] + w->washx[k / nc];
        w->vp[k][1] = vel[1] + c[1];
        w->vp[k][2] = vel[2] + c[2];
    }
    real wid = m->flap_sat_deg - m->flap_stall_deg;
    real eff_s[2], delta_s[2], sd2_s[2];
    for (int side = 0; side < 2; side++) {
        real deg = elev[side];
        real adeg = fabsf(deg);
        real excess = adeg - m->flap_stall_deg;
        real lost = 0.0f;
        if (excess > 0) lost = excess - wid * (1.0f - expf(-excess / wid));
        eff_s[side] = m->flap_effectiveness * (1.0f - lost / (adeg > m->flap_stall_deg ? adeg : m->flap_stall_deg));
        delta_s[side] = deg * TS_D2R;
        real sd = sinf(delta_s[side]);
        sd2_s[side] = sd * sd;
    }
    for (int i = lane; i < ns; i += 32) {
        int rev = w->rev[i] > 0.5f;
        real un = w->un[i], wn = w->wn[i], vn = w->vn[i];
        w->alpha[i] = rev ? atan2f(wn, -un) : atan2f(wn, un);
        real re = rho * vn * m->chord[i] / m->mu;
        real clmax = ts_clip(m->clmax_c[i] + m->cl_max_re_gain * logf(re > 1e3f ? re : 1e3f), 0.2f, m->cl_max_ceiling);
        w->clmax[i] = clmax;
        real vfl = vn > 0.5f ? vn : 0.5f;
        w->vfl[i] = vfl;
        w->a_s[i] = clmax / (2.0f * TS_PI);
        w->g2a[i] = m->k_len[i] / (TS_PI * vfl * m->chord[i]);
        int side = m->right[i] > 0.5f ? 1 : 0;
        real eff = eff_s[side], delta = delta_s[side];
        real fls = (rev ? m->lift_rev0[i] : m->lift_fwd0[i]) * eff;
        real fms = rev ? 0.0f : m->mom_fwd0[i] * eff;
        fls *= m->flap[i] * m->scale[i];
        fms *= m->flap[i] * m->scale[i];
        real al0 = rev ? 0.0f : m->alpha_l0[i];
        w->shift[i] = fls * delta / (2.0f * TS_PI) - al0 + w->a_q[i];
        w->kf[i] = rev ? 0.0f : m->flap_clmax_keep * fls * delta / (2.0f * TS_PI);
        w->flap_m[i] = fms * delta;
        w->flap_cd[i] = rev ? 0.0f : m->flap_cd0[i] * sd2_s[side];
        real de = m->flap[i] * eff * m->scale[i] * delta;
        w->d_eff[i] = de;
        if (de != 0.0f) { w->sde[i] = sinf(de); w->cde[i] = cosf(de); } else { w->sde[i] = 0.0f; w->cde[i] = 1.0f; }
    }
    __syncwarp();
    for (int k = lane; k < np; k += 32) {
        int i = k / nc;
        if (m->flap_panel[k] > 0.5f && w->sde[i] != 0.0f) {
            real sd = w->sde[i], cd = w->cde[i];
            real nrm[3] = {m->nrm0[k][0] * cd + m->tng0[k][0] * sd,
                           m->nrm0[k][1] * cd + m->tng0[k][1] * sd,
                           m->nrm0[k][2] * cd + m->tng0[k][2] * sd};
            w->rhs[k] = ts_dot(w->vp[k], nrm);
        } else {
            w->rhs[k] = ts_dot(w->vp[k], m->nrm0[k]);
        }
    }
    __syncwarp();
    // gam_lin = inv @ rhs: lane r takes rows r, r + 32, ...; column k is contiguous in invT
    for (int r = lane; r < np; r += 32) {
        float acc = 0.0f;
        for (int k = 0; k < np; k++) acc += m->invT[(size_t)k * np + r] * w->rhs[k];
        w->gam[r] = acc;
    }
    __syncwarp();
    for (int i = lane; i < ns; i += 32) {
        real g = 0, a = 0;
        for (int k = 0; k < nc; k++) { g += w->gam[i * nc + k]; a += w->rhs[i * nc + k] * m->w2d[i][k]; }
        w->gam0[i] = g;
        real a2d = a / (TS_PI * w->vfl[i]);
        w->a2d[i] = a2d;
        real a_c = w->alpha[i] + w->shift[i] - w->kf[i];
        real kept = w->rev[i] > 0.5f ? 0.0f
            : m->lift[i] * (ts_clip(a_c, -w->a_s[i], w->a_s[i]) + w->kf[i] * ts_flap_fade(m, a_c, w->a_s[i]));
        w->dal[i] = a2d - kept;
        w->vdal[i] = w->vfl[i] * w->dal[i];
    }
    __syncwarp();
    for (int i = lane; i < ns; i += 32) {
        real h = 0;
        for (int j = 0; j < ns; j++) h += m->H[i * ns + j] * w->vdal[j];
        real a3d = (w->gam0[i] - h) * w->g2a[i];
        w->a_ind[i] = w->rev[i] > 0.5f ? 0.0f : (w->a2d[i] - w->dal[i]) - a3d;
    }
    for (int r = lane; r < np; r += 32) {
        float acc = 0.0f;
        for (int j = 0; j < ns; j++) acc += m->GT[(size_t)j * np + r] * w->vdal[j];
        w->gam[r] -= acc;
    }
    __syncwarp();
    real f[3] = {0, 0, 0}, mo[3] = {0, 0, 0}, My = 0.0f;
    for (int i = lane; i < ns; i += 32) {
        int rev = w->rev[i] > 0.5f;
        real a_flow = w->alpha[i] - w->a_ind[i];
        real a_c = a_flow + w->shift[i] - w->kf[i];
        real sgn = a_c >= 0.0f ? 1.0f : -1.0f, aa = fabsf(a_c), as = w->a_s[i], cm_ = m->cdmax;
        real cl, cd;
        if (aa <= as) {
            cl = 2.0f * TS_PI * a_c;
            cd = m->cd0[i];
        } else {
            real sa = sinf(as), ca = cosf(as);
            real a2 = (w->clmax[i] - cm_ * sa * ca) * sa / (ca * ca);
            real sp = sinf(aa), cp = cosf(aa);
            cl = sgn * (0.5f * cm_ * sinf(2.0f * aa) + a2 * cp * cp / (sp > 1e-6f ? sp : 1e-6f));
            real s2 = sp * sp, s2s = sa * sa, den = 1.0f - s2s;
            cd = m->cd0[i] + (cm_ - m->cd0[i]) * (s2 - s2s) / (den > 1e-6f ? den : 1e-6f);
            if (cd < 0) cd = 0;
        }
        cl += 2.0f * TS_PI * w->kf[i] * ts_flap_fade(m, a_c, as);
        cl *= m->lift[i];
        cd += w->flap_cd[i];
        real cm = rev ? 0.0f : (m->cm0[i] - 0.25f * TS_PI * w->a_q[i] + w->flap_m[i]) * m->lift[i];
        real qd = 0.5f * rho * w->v2[i], dA = m->dA[i];
        real sa = sinf(a_flow), ca = cosf(a_flow), xs = rev ? -1.0f : 1.0f;
        real fl = qd * dA * cl, fd = qd * dA * cd;
        real fspan = -0.5f * rho * fabsf(w->vs[i]) * w->vs[i] * 0.5f * m->cd0_w * dA;
        real f_l[3], f_d[3];
        for (int a = 0; a < 3; a++) {
            real fdir = m->c_hat[i][a] * (sa * xs) - m->n_hat[i][a] * ca;
            real ddir = -m->c_hat[i][a] * (ca * xs) - m->n_hat[i][a] * sa;
            f_l[a] = fdir * fl;
            f_d[a] = ddir * fd + m->s_hat[i][a] * fspan;
            f[a] += f_l[a] + f_d[a];
        }
        const real *rf = rev ? m->rf75[i] : m->rf25[i];
        real rl[3] = {rev ? rf[0] : m->xl[i], rf[1], rf[2]};
        real t1[3], t2[3];
        ts_cross(rl, f_l, t1);
        ts_cross(rf, f_d, t2);
        mo[0] += t1[0] + t2[0]; mo[1] += t1[1] + t2[1]; mo[2] += t1[2] + t2[2];
        My += qd * m->chord[i] * dA * cm;
    }
    for (int k = lane; k < np; k += 32) {
        real air[3] = {-w->vp[k][0], -w->vp[k][1], -w->vp[k][2]};
        real g = w->gam[k];
        for (int leg = 0; leg < 2; leg++) {
            const real *dl = leg ? m->lb[k] : m->la[k];
            const real *mid = leg ? m->mb[k] : m->ma[k];
            real gdl[3] = {g * dl[0], g * dl[1], g * dl[2]}, fl[3], t[3];
            ts_cross(air, gdl, fl);
            fl[0] *= rho; fl[1] *= rho; fl[2] *= rho;
            ts_cross(mid, fl, t);
            for (int a = 0; a < 3; a++) { f[a] += fl[a]; mo[a] += t[a]; }
        }
    }
    for (int a = 0; a < 3; a++) { F[a] = ts_wsum(f[a]); M[a] = ts_wsum(mo[a]); }
    M[1] += ts_wsum(My);
    real sp = sqrtf(ts_dot(vel, vel));
    for (int a = 0; a < 3; a++) F[a] -= 0.5f * rho * sp * vel[a] * m->parasite_cda;
    ts_body_side(m, vel, om, F, M);
    real mx = m->cgX - m->motor_x_aft;
    for (int i = 0; i < 2; i++) {
        real side = i == 0 ? 1.0f : -1.0f;
        real r[3] = {mx, side * m->motor_y, m->motor_z + m->cgZ}, ft[3] = {thr[i], 0, 0}, t[3];
        F[0] += thr[i];
        ts_cross(r, ft, t);
        M[0] += t[0]; M[1] += t[1]; M[2] += t[2];
    }
}
