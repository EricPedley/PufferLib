// The waypoint task on the CPU plant, on one course from a standing hover (the firmware laps' course: ts_cloud/joint/course_lap.f64, 19 points).
// gcc -O3 -march=native -ffast-math -fno-finite-math-only -w -DTS_DR_FLIGHT -DTS_JOINT -DTS_WIND_OBS -DWP_NOSPEED -DWP_FINE -DTS_DR_SIDESLIP -Iocean/tailsitter ts_cloud/joint/gate_cpu.c -o gate_cpu -lm
// [DLY=4ms steps] [NOISE=std] [WIPE=steps] [WHERE=1] [SEED=7] [GROUND=10 m below the start] [THRUST=x the model's] [EST=1 judged in the INS's frame] gate_cpu POLICY.bin COURSE.f64 N ROUND_INT8 EPISODES W20 DR INS
// jF3 (or any 2-layer joint checkpoint) flying the acro task on the CPU plant: the rebuild's check
// against the flight, before any GPU time.   gcc -O3 -march=native [-DTS_DR_FLIGHT] -Iocean/tailsitter
//   ts_joint_cpu.c -o ts_joint_cpu -lm;  ts_joint_cpu POLICY.bin OUT.f32 [episodes] [dr] [cruise 0/1] [seconds]
// OUT: per episode and 4 ms step: t, p q r (rad/s), sp p q r, elevon commands L R (deg), V, crashed
#include <stdio.h>
#include "ts_core.h"
#include "ts_manual.h"
#include "ts_wp.h"
#define H 96
#define NO 71
static float We[H][NO], Wd[5][H], Wl[2][3 * H][H];
static void load(const char *p) {
    static float w[70000];
    FILE *f = fopen(p, "rb"); size_t n = fread(w, 4, 70000, f); fclose(f);
    size_t o = 0;
    if (n == 63076) {        // a TS_BC build's (BC 5 more encoder columns, unused): dropped
        for (int i = 0; i < H; i++) memmove(w + i * NO, w + i * (NO + 5), 4 * NO);
        memmove(w + H * NO, w + H * (NO + 5), 4 * (n - H * (NO + 5)));
        n -= 5 * H;
    }
#define TAKE(dst, c) do { o = (o + 3) / 4 * 4; memcpy(dst, w + o, 4 * (c)); o += (c); } while (0)
    float ls[4];
    TAKE(We, H * NO); TAKE(Wd, 5 * H); TAKE(ls, 4); TAKE(Wl[0], 3 * H * H); TAKE(Wl[1], 3 * H * H);
    if (o != n) { fprintf(stderr, "size %zu %zu\n", o, n); exit(1); }
}
static float sg(float v) { return 1.0f / (1.0f + expf(-v)); }
static void net(const float *o, float h[2][H], float *a) {
    float x[H], c[3 * H];
    for (int i = 0; i < H; i++) { x[i] = 0; for (int k = 0; k < NO; k++) x[i] += We[i][k] * o[k]; }
    for (int l = 0; l < 2; l++) {
        for (int i = 0; i < 3 * H; i++) { float s = 0; for (int k = 0; k < H; k++) s += Wl[l][i][k] * x[k]; c[i] = s; }
        for (int i = 0; i < H; i++) {
            float g = c[i] >= 0 ? c[i] + 0.5f : sg(c[i]), z = sg(c[H + i]);
            h[l][i] += z * (g - h[l][i]);
            float pg = sg(c[2 * H + i]);
            x[i] = pg * h[l][i] + (1 - pg) * x[i];
        }
    }
    for (int k = 0; k < 4; k++) { a[k] = 0; for (int i = 0; i < H; i++) a[k] += Wd[k][i] * x[i]; }
}

static void rnd(float *w,int r,int c){ for(int i=0;i<r;i++){ float m=0; for(int k=0;k<c;k++) m=fmaxf(m,fabsf(w[i*c+k])); if(m>0) for(int k=0;k<c;k++) w[i*c+k]=rintf(w[i*c+k]*127/m)*m/127; } }
// gatecpu POLICY COURSE.f64(n x 3) n round episodes w20 dr ins : the firmware laps' course on the training plant, hover starts
static int cmpr(const void*a,const void*b){ real x=*(real*)a,y=*(real*)b; return (x>y)-(x<y); }
static real MV[200000],ML[200000],MT[200000],LO[20000],HL[20000]; static int NM=0,NL=0; static double THR,EY,HY;
#define PCT(A,N,q) ((N)?A[(int)((q)*((N)-1))]:0)
int main(int c, char **v) {
    load(v[1]); if (atoi(v[4])) { rnd(&We[0][0],H,NO); rnd(&Wd[0][0],5,H); rnd(&Wl[0][0][0],3*H,H); rnd(&Wl[1][0][0],3*H,H); }
    int n=atoi(v[3]), ne=atoi(v[5]); static WPSet w; double P[WP_MAX][3]; FILE*f=fopen(v[2],"rb"); if(fread(P,24,n,f)!=(size_t)n) return 1; fclose(f);
    w.n=n; w.hold=1; for(int i=0;i<n;i++) for(int q=0;q<3;q++) w.p[i][q]=P[i][q]-(q==1?0:P[0][q]);
    real y0=w.p[0][1]; for(int i=0;i<n;i++) w.p[i][1]-=y0;
    for (int i=0;i<n;i++){ int ip=i==0?n-2:i-1,in=i==n-1?1:i+1; real d[3]; for(int q=0;q<3;q++) d[q]=w.p[in][q]-w.p[ip][q]; real nv=sqrt(ts_dot(d,d));
        if(nv<1e-6){ for(int q=0;q<3;q++) d[q]=w.p[i][q]-w.p[ip][q]; nv=sqrt(ts_dot(d,d))+1e-12; } for(int q=0;q<3;q++) w.nrm[i][q]=d[q]/nv; }
    static Tailsitter e; static float ob[256],rw,tm; float act[4]={0};
    e.observations=ob; e.rewards=&rw; e.terminals=&tm; e.actions=act;
    e.substeps=4; e.max_steps=1000000; e.max_pos_err=1e9f; e.dr_scale=atof(v[7]); e.dr_start=1; e.p_start_zero=1;
    e.w20_max=atof(v[6]); e.wind_model=1; e.wind_pow=1; e.wind_alt=10; e.gust_vref=6; e.noise_cap=1; e.obs_noise=1; e.ground=atof(getenv("GROUND")?:"10");
    e.ins=atoi(v[8]); e.ins_scale=2; e.wind_est=1; e.rng=atoi(getenv("SEED")?:"7"); ts_init(&e); TSModel*m=(TSModel*)e.m; if(getenv("THRUST")) m->thrust_scale*=atof(getenv("THRUST"));
    const double HF=atof(getenv("HOLD_FROM")?:"0");      // the hold's distance from this long (s) after the finish
    const int LEN=atoi(getenv("LEN")?:"26"), CARD=getenv("CARD")!=0;      // seconds a lap; the firmware card's scores (ts_logs/joint/card.py) a lap
    const int ES=getenv("EST")!=0; static float db[16][4]; float nz[4]={0}; int D=atoi(getenv("DLY")?:"0"); const int DC=atoi(getenv("DLYC")?:"3");      // which are late: 1 the elevons, 2 the motors, 3 both
    float NS=atof(getenv("NOISE")?:"0"); int st=0,sg[WP_MAX]={0}; double sv=0; double Tg=0,Tm=0; int good=0,tot=0,fin=0,dead=0; double sat=0,hd=0,ht=0; 
    FILE*TR=getenv("TRAJ")?fopen(getenv("TRAJ"),"w"):0;       // 50 Hz: episode t, x y z (y up), v, quaternion, rates, elevons L R (deg), pwm R L, gate, done, crashed
    for(int ep=0;ep<ne;ep++){
        ts_reset(&e); real*x=e.x; real psi=ts_unif(&e,0,2*TS_PI);
        x[0]=ts_unif(&e,-3,3); x[1]=ts_unif(&e,-1,1); x[2]=ts_unif(&e,-3,3); x[3]=x[4]=x[5]=0; x[10]=x[11]=x[12]=0;
        real q0[4],qy[4]={cos(psi/2),0,sin(psi/2),0}; memcpy(q0,m->trim_x+6,sizeof q0); ts_qmul(qy,q0,x+6);
        memcpy(e.xe,x,sizeof e.xe); if(e.ins) ts_ins_start(&e);
        float h[2][H]={{0}},prev[4]={0},a[4]={0},o[NO]; int g=1,done=0,cr=0; double tf=0,miss=0; int ng=0; TSMan M={0}; real lo=1e9,hl=1e9; real LE[8]={0},WE[2]={0}; double cw[2]={0},cm[2]={0},co[3]={0},c2=0; int cn[2]={0}; static float cd[4000]; real ul[2]={-1,-1};
        const char*wz=getenv("WIPE"); int wp=wz?atoi(wz):0;
        for(int k=0;k<250*LEN&&!cr;k++){ if(wp&&!done&&k%wp==0) memset(h,0,sizeof h);
            if(k%2==0){ real rt[2]={m->trim_x[15],m->trim_x[16]}; man_obs(&M,x,rt,prev,o);
                real wn[3]={e.est.wind[0],e.est.wind[1],e.est.wind[2]}; wp_obs_wind(&w,g,e.ins?e.xe:x,rt,prev,wn,o+NO-WP_OBS_WIND);
                net(o,h,a); for(int i=0;i<4;i++) prev[i]=a[i]=tanhf(a[i]); }
            if(k==0) for(int q=0;q<16;q++) memcpy(db[q],a,sizeof a); memcpy(db[k%16],a,sizeof a); float*ad=db[(k-D+1600)%16]; if(k<D) ad=db[0]; float am[4]; for(int q=0;q<4;q++) am[q]=(q<2?DC&1:DC&2)?ad[q]:a[q]; ad=am;
            float an[4]; if(k%2==0) for(int i=0;i<4;i++) nz[i]=NS*ts_normal(&e); for(int i=0;i<4;i++) an[i]=ts_clip(ad[i]+nz[i],-1,1);
            real u[4]; for(int i=0;i<4;i++) u[i]=i<2?ts_clip(m->trim_u[i]+an[i]*45.0,-m->emax,m->emax):ts_clip(m->trim_u[i]+an[i]*0.64,TS_PWM_MIN,1.0);
            real p0[3],pt[3]; for(int i=0;i<3;i++){p0[i]=(e.ins?e.xe:x)[i];pt[i]=x[i];}
            if(e.ins){ real Ra[3][3],Rb[3][3],c=0; ts_qrot(x+6,Ra); ts_qrot(e.xe+6,Rb); for(int q=0;q<3;q++) c+=Ra[1][q]*Rb[1][q];     // the angle between the true and the estimated up, in the body
                for(int q=0;q<6;q++) LE[q]=e.xe[q]-x[q]; LE[6]=acos(ts_clip(c,-1,1))*57.29578; LE[7]=sqrt(ts_dot(x+3,x+3)); if(fabs(LE[1])>fabs(WE[0])) WE[0]=LE[1]; if(LE[6]>WE[1]) WE[1]=LE[6]; }
            memcpy(e.xprev,x,sizeof e.xprev); ts_physics(&e,u); real p1[3]={x[0],x[1],x[2]}; ts_step_end(&e,a,0,0);
            if(CARD&&k%2==1){ int b=done?(k*.004-tf>=4&&k*.004-tf<12?1:-1):0; if(b>=0){ cw[b]+=ts_dot(x+10,x+10); if(ul[0]>=0) cm[b]+=fabs(u[2]-ul[0])+fabs(u[3]-ul[1]); cn[b]++; }
                if(b==1){ real d[3]; for(int q=0;q<3;q++){ d[q]=(e.ins?e.xe:x)[q]-w.p[n-1][q]; co[q]+=d[q]; } real q2=ts_dot(d,d); c2+=q2; if(cn[1]<=4000) cd[cn[1]-1]=sqrt(q2); } ul[0]=u[2]; ul[1]=u[3]; }
            if(done) hl=fmin(hl,p1[1]-w.p[n-1][1]); else lo=fmin(lo,p1[1]);
            if(TR&&k%5==0) fprintf(TR,"%d %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.4f %.4f %.4f %.4f %.2f %.2f %.2f %.1f %.1f %.3f %.3f %d %d %d\n",ep,k*.004,p1[0],p1[1],p1[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9],x[10],x[11],x[12],u[0],u[1],u[2],u[3],g,done,tm>0);
            if(tm>0){cr=1;break;}
            real er=0,et; if(ES&&done) for(int q=0;q<3;q++) p1[q]=e.xe[q];

            if(done){ real d[3]={p1[0]-w.p[n-1][0],p1[1]-w.p[n-1][1],p1[2]-w.p[n-1][2]}; if(k*.004-tf>=HF){ hd+=sqrt(ts_dot(d,d)); ht++; } sat+=.5*((u[2]>.97)+(u[3]>.97)); THR+=.5*(u[2]+u[3]); if(!e.ins) ; EY+=e.xe[1]-p1[1]; HY+=p1[1]-w.p[n-1][1]; }
            else if(wp_crossed(&w,g,p0,e.ins?e.xe:x,&er)){ if(!wp_crossed(&w,g,pt,p1,&et)) et=er; if(ES){ et=er; for(int q=0;q<3;q++){ pt[q]=p0[q]; p1[q]=e.xe[q]; } }
                { real sd0=wp_side(&w,g,pt),sd1=wp_side(&w,g,p1),f=sd1!=sd0?-sd0/(sd1-sd0):0; f=ts_clip(f,0,1); real cy=pt[1]+f*(p1[1]-pt[1])-w.p[g][1]; if(NM<200000){ MV[NM]=cy; ML[NM]=sqrt(fmax(et*et-cy*cy,0)); MT[NM++]=et; } }
                ng++; miss+=et; tot++; good+=et<2; if(g==n-1){done=1;tf=k*.004;} else g=wp_advance(&w,g,e.ins?e.xe:x); }
        }
        if(CARD&&cn[1]>=900){ int m1=cn[1]; for(int q=0;q<3;q++) co[q]/=m1; double st2=ts_dot(co,co); int cf(const void*a,const void*b){ float f=*(float*)a-*(float*)b; return (f>0)-(f<0); } qsort(cd,m1,4,cf);
            printf("CARD %d t %.2f hold %.3f steady %.3f wander %.3f up %.3f hover_turn %.3f hover_mot %.3f lap_turn %.3f lap_mot %.3f\n",ep,tf,cd[m1/2],sqrt(st2),sqrt(fmax(c2/m1-st2,0)),co[1],sqrt(cw[1]/m1),cm[1]/(m1*.008),sqrt(cw[0]/cn[0]),cm[0]/(cn[0]*.008)); }
        if(getenv("PER")){       // a line per lap: thrust / weight standing at full throttle, the drawn airframe, the outcome
            real xs[TS_NX],uf[4]={0,0,1,1},th=0; memcpy(xs,m->trim_x,sizeof xs); TSPlant pl=e.plant; for(int q=0;q<3;q++) pl.wind[q]=pl.f_ext[q]=pl.m_ext[q]=0;
            for(int q=0;q<400;q++){ real k0[13]; memcpy(k0,m->trim_x,sizeof k0); ts_step(&pl,xs,uf,.001); memcpy(xs,k0,sizeof k0); }
            { TSLoads Ls; real vv[3],ee[2]; ts_accel_pre(&pl,xs,&Ls,vv,ee); th=Ls.thr[0]+Ls.thr[1]; }
            printf("LAP %d done %d crashed %d gate %d t %.2f tw %.3f servo %.3f delay %d kroll %.2f kpitch %.2f kelev %.2f mass %.3f w20 %.2f gates %d miss %.3f | est-true pos %.2f %.2f %.2f vel %.2f %.2f %.2f tilt %.1f deg | worst height err %.2f tilt %.1f | speed %.1f\n",ep,done,cr,g,done?tf:0,th/(pl.mass*TS_G),pl.servo_tau,e.nde,pl.k_roll,pl.k_pitch,pl.k_elev,pl.mass,e.w20,ng,ng?miss/ng:0,LE[0],LE[1],LE[2],LE[3],LE[4],LE[5],LE[6],WE[0],WE[1],LE[7]); }
        if(NL<20000){ LO[NL]=lo; HL[NL++]=done?hl:0; }
        if(done){fin++;Tg+=tf;} if(cr)dead++; if(!done&&!cr){ st++; sg[g]++; sv+=sqrt(ts_dot(x+3,x+3)); } Tm+=miss; 
    }
    if(getenv("WHERE")){ printf("%s stuck %d, end speed %.1f, at gate:",strrchr(v[1],'/')+1,st,sv/(st?st:1)); for(int i=0;i<n;i++) if(sg[i]) printf(" %d:%d",i,sg[i]); printf("\n"); }
    printf("delay %2d ms noise %.2f ",D*4,NS); printf("%-10s rounded %s wind %s dr %s ins %s | finished %3d/%d in %5.1f s | crashed %d | gates/ep %.1f, good %.0f%%, mean miss %.2f | hold: at full %.0f%%, %.2f m\n",strrchr(v[1],'/')+1,v[4],v[6],v[7],v[8],fin,ne,fin?Tg/fin:0,dead,(double)tot/ne,100.0*good/(tot?tot:1),Tm/(tot?tot:1),100*sat/(ht?ht:1),hd/(ht?ht:1));
    printf("  hold throttle %.3f, height off finish %.2f, estimate minus true height %.2f\n",THR/ht,HY/ht,EY/ht); qsort(MV,NM,sizeof(real),cmpr); qsort(ML,NM,sizeof(real),cmpr); qsort(MT,NM,sizeof(real),cmpr); qsort(LO,NL,sizeof(real),cmpr); qsort(HL,NL,sizeof(real),cmpr);
    printf("  ground %.1f | miss p50 %.2f p90 %.2f p99 %.2f | vertical p5 %.2f p50 %.2f p95 %.2f | sideways p50 %.2f p90 %.2f | lowest while racing p50 %.1f p10 %.1f p2 %.1f, holding p50 %.1f p10 %.1f p2 %.1f\n",
        e.ground,PCT(MT,NM,.5),PCT(MT,NM,.9),PCT(MT,NM,.99),PCT(MV,NM,.05),PCT(MV,NM,.5),PCT(MV,NM,.95),PCT(ML,NM,.5),PCT(ML,NM,.9),PCT(LO,NL,.5),PCT(LO,NL,.1),PCT(LO,NL,.02),PCT(HL,NL,.5),PCT(HL,NL,.1),PCT(HL,NL,.02));
}
