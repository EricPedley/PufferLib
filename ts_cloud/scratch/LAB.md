# Lab book: from-scratch joint policy, 12-30 evening

One card, one run at a time, short runs (300M steps, about 3 minutes, the whole schedule compressed into them). Each run changes one
thing, has its prediction written before it starts, and is read (curves during, `bench.py` after) before the next is chosen.
Full length (1.8B) only for a recipe that has won short.

**Target:** fm4 beaten on every firmware score but lap time. YR1a's gaps: acro yaw (1.7 against 1.2 deg/s), hold (0.55 against 0.44 m).

**Before any training (free, on the laptop):**
- Seeds alone (4 of YR1a) move, as sd: miss 0.11 m, hold 0.04 m, yaw 0.10 deg/s, roll 0.6, pitch 1.1, crashes 3 points, lap 0.8 s.
- `bench.py` (the training simulator printing the firmware card's scores, 10 s a policy) ranks the flown policies as the firmware does,
  except the hover's turning of YT1b and YV1a, which are calm there and swing at 0.4-0.9 Hz on a quarter of the firmware's laps.
- The missing piece is time: on the FC the outputs leave 5.9 ms after the inputs were read; training had 0 (elevons 0-18 ms and motors 1-4 ms
  of transport delay after that). With 16 ms more, YT1b swings in the training simulator too (restless laps 11 % -> 35 %).
- Acro yaw against that delay (0 / 3 / 6 / 9 ms), mean deg/s: fm4 3.7 / 4.5 / 6.6 / 11.8, YR1a 4.2 / 5.3 / 8.3 / 14.6, YT1b 3.9 / 5.0 / 8.7 / 17.2;
  flights whose yaw shakes: fm4 0 / 3 / 14 / 53 %, YR1a 0 / 5 / 31 / 80 %. Nobody was trained for it.
- The hold's error is a steady offset, not a wander: YR1a stands 0.22 m too high, YT1b 0.02 m.

`puffer_late` is the trainer with 5-9 ms from inputs to outputs on all four channels (`TS_DR_COMPUTE`); `bench.py` has it too.

| run | change | prediction | result |
|---|---|---|---|
| ZA1 | YR1a's recipe at 300M | worse than at 1.8B everywhere, laps ~20 s; the reference for the short runs | wrong: no lap finished at 199M. Every run, short or long, needs ~100M steps before it passes gates; here the gate had narrowed, the costs half grown and the rate fallen 3 times by then. The schedule must start when it can fly |
| ZB1 | ZA1 + a warm-up: all schedules stand still for 100M steps, then run over 300M (`warm=1e8`, 400M in all) | about YR1a at 600M: laps 15-18 s, miss 0.5 m, crashes 15 % | better than that but for the laps: with the delay, against YR1a at 1800M: miss 0.31 (0.41) m, worst tenth 1.51 (1.22), crashes 10.4 (10.0) %, hold 0.38 (0.34) m, hover turning 0.56 (0.35), yaw 10.5 (10.0), laps 19.7 (14.4) s. A quarter of the steps: **the reference for the short runs** |
| ZB2 | ZB1 + the delay | shaking flights 30 % -> under 5 %, yaw under the delay 10 -> 6 deg/s; restless hovers fewer; roll/pitch 2-5 deg/s worse without the delay | shaking 39 -> 2 % of flights, median yaw 6.1 -> 2.4: right. Mean yaw 10.5 -> 9.0 only, and laps worse (crashes 10 -> 19 %, 12 % unfinished): wrong. Take-off 30M later; yaw stands at 25 deg/s for the first 130M steps, where its reward exp(-e / 5.7 deg/s) is flat |
| ZB3 | ZB2 + the yaw penalty in a line (`TS_MAN_YL=1`, 0.2 before): a slope at any distance | yaw falls from the start; mean 9.0 -> 6; roll and pitch the same; crashes a little fewer | yaw 10 deg/s at 45M steps (25 without), at the end 9.0 -> 6.2 under the delay, ahead of fm4 (7.9): right. Crashes 19 -> 8 %: better than thought. But 14 % unfinished (slow, on airframes with weak pitch power), hold 0.65 m, pitch 90 -> 93 (ZB1: 83) |
| (firmware) | ZB1, ZB2 in acro, 12 tests | ZB2 ahead on yaw | wrong: ZB1 10.2 deg/s, yaw 1.07 (fm4 14.3, 1.12); ZB2 17.0, yaw 1.23, pitch 38 (ZB1 20). The firmware flies one airframe, and that one does not shake: the delay's gain does not show there, its price does |
| ZC1 | ZB1 + `TS_MAN_YL=1` (no delay) | yaw without the delay 4.75 -> 4.2, laps and roll/pitch the same as ZB1; still shaking under the delay | yaw 4.88 -> 4.90 in training: no gain without the delay: wrong. Pitch 83 -> 94, hold 0.38 -> 1.09 m, crashes 10 -> 18 %: a price, or the seed? |
| (firmware) | ZB1, ZB2, 8 laps | the delay calms the hover | wrong: turning ZB1 0.61, ZB2 0.88 rad/s (fm4 0.47), hold 0.58 and 0.99 m (0.46). The cause is elsewhere (`tools/why.py`): a hover gets restless on airframes with weak pitch power (weakest third 33 % of the hovers, strongest 3 %) and in wind, not with delay, thrust, servo or roll power; the firmware flies pitch power 0.67 in 4 m/s, always. On such laps the training simulator ranks the policies about as the firmware does (`tools/fwlike.py`) |
| ZB1b | ZB1, seed 2 | the noise of a 400M run: miss +-0.1 m, hold +-0.1 m, pitch +-3, yaw +-0.3 | pitch 83 and 89, yaw 10.5 and 10.7, miss 0.31 and 0.34, crashes 10 and 11 %: right; but laps 20 and 27 s: how fast a run flies is luck at the take-off, and in 400M steps it stays so (the long runs gain their speed, 21 -> 15 s, from 150M to 750M, while the costs are low) |
| (real flight, 12-25) | jF3 in acro, 208 s | it shakes in yaw if the delay matters as it stands | wrong: yaw error 2.4 deg/s against the logged setpoint, at 6-10 Hz 1.0 deg/s rms (the simulator: 1.4 without delay, 2.2 with 6 ms). The plane as built stands its delay; training with it insures other draws of the airframe, nothing seen in the air |
| (firmware) | ZB3 in acro, 12 tests | as ZB1 or better | wrong: pitch 42 deg/s (ZB1 20, ZB2 38), yaw 1.22 (ZB1 1.07). Twice the delay in training costs pitch and gains nothing the firmware or the plane shows: **out of the recipe** (kept as an option). Where the firmware's yaw is bad (YR1a, YT1c: 1.7-2.0) it is a steady offset of 1-1.7 deg/s at rest, a matter of the seed |
| ZD1 | ZB1 with a warm-up of 400M (700M in all) | the speed comes in the warm-up: 16-17 s at 400M and kept; crashes there high (20 %), at the end as ZB1; hold 0.37 -> 0.33 m, pitch 83 -> 80 | speed: right and more (12.7 s at 400M, 13.3 at the end; YR1a 14.5 after 1800M). Hold 0.41 -> 0.26 m (fm4 0.28), restless hovers 23 -> 4 % (fm4 36, YR1a 10): the best hover yet, not foreseen. Pitch 74 -> 72.5. Misses 0.31 -> 0.59 m, worst tenth 1.6 -> 2.0: the price of the speed |
| ZD2 | ZD1 with the final gate 0.6 m wide (0.85) | miss 0.59 -> 0.40, worst tenth 2.0 -> 1.5, laps 13 -> 15-16 s, the hover as it is | miss 0.55, worst tenth 2.45, laps 13.5, crashes 10 -> 25 %: wrong. A policy that has learned to fly fast does not slow down for a narrower gate, it clips it or crashes. (Its first 400M repeat ZD1's: take-off 30M steps apart, the same at 400M: a long warm-up also evens out the seeds) |
| (firmware) | ZD1, 12 laps, 12 acro tests | the hover calm as in the training simulator | right: turning 0.40 rad/s (fm4 0.51), motors 0.14 (0.37), both clear lap by lap; laps 11.0 s (13.7); miss 0.99 / 2.46 m (0.80 / 1.64), hold 0.51 (0.46), acro 9.3 deg/s (14.3), yaw 1.43 (1.12) |
| ZD3 | ZD1 with twice the cost of turning (`env.w_rate` 0.0004) | laps 13 -> 16-17 s, miss 0.59 -> 0.35 m, worst tenth 2.0 -> 1.3, lap turning 2.5 -> 1.8; the hover as it is | laps 11.3 s, miss 0.50 / 1.92 m, crashes 15 %: wrong, faster still. In the warm-up the costs stand at a fifth, the doubled one too; there the laps go 21 -> 15 -> 12 s at 200 / 300 / 400M and the crashes 16 -> 32 % in the last 100M. The warm-up's length sets the speed |
| ZD4 | ZD1 with the miss charged down to -3 (`TS_GATE_FLOOR=-3`): at -1 all misses over 1.7 m cost the same, and a tenth of ZD1's are over 2 m | worst tenth 2.0 -> 1.4 m, miss 0.59 -> 0.45, laps 13 -> 14.5 s, crashes the same | worst tenth 1.34, laps 14.5: right; miss 0.51: less than hoped; crashes 10 -> 17 %, restless hovers 4 -> 26 %: wrong |
| (firmware) | ZD3, 8 laps | | two ground hits, miss 0.85 / 2.35: out |
| ZE1 | ZD4 with 600M of tightening for 300M (1000M in all) | the tightening buys the polish: crashes 17 -> 8 %, restless 26 -> 10 %, hold 0.32 -> 0.27, miss 0.51 -> 0.42; laps 14 s | crashes 15 -> 9 %, restless 22 -> 11 %, hold 0.32 -> 0.22 m (fm4 0.28), laps 13.5 s: right; miss 0.49 -> 0.46 only |
| (firmware) | ZD4, 12 laps, 12 acro tests | | acro the best yet, 8.4 deg/s, yaw 1.04 (fm4 1.12); miss 0.83 / 1.39 (0.82 / 1.60), hover motors 0.23 (0.40), turning 0.52 (0.51), hold 0.53 (0.48) |
| ZE2 | ZE1 with a warm-up of 250M (1000M in all) | slower and so more precise: laps 15.5 s, miss 0.46 -> 0.36, worst tenth 1.38 -> 1.1; hold and hover as they are | laps 13.2 s, miss 0.50 / 1.18: wrong (the speed is not the warm-up's length alone). Crashes 9 -> 29 %, 48 of 68 at the finish: it comes at 18-19 m/s, brakes 4 m before the last gate, dives through and falls 3-4 m into the ground (`tools/finish.py`). ZD2 did the same (22 of three runs' 53 at gate 18). The hold pays about 8 a second, so a second gained is worth a 20 % risk of a crash at 16 |
| (firmware) | ZE1, 12 laps, 12 acro tests | | the closest yet: nothing clearly worse than fm4; clearly better hover motors, hover turning, roll, all acro; level: hold, miss (+0.08 m), lap turning, lap time, yaw |
| ZE3 | ZE2 with a crash at 32 for 16 (`env.crash_penalty`) | crashes at the finish 48 -> under 5 of 240, all crashes under 10 %; laps 14 s, miss 0.45; take-off perhaps later | finish 48 -> 1, all 29 -> 7.5 %: right; laps 14.7 s, miss 0.49 / 1.21; it takes off sooner, not later (crashes in the first tenth 3.7 -> 2.2 per 10 s). Hold 0.30, restless 23 % (ZE1 0.22, 11 %) |
| (firmware) | ZE2, 6 laps | ground hits as in the training simulator | right: two |
| (look) | misses gate by gate (`tools/missat.py`) | | at the corners (the 97 deg turn: 1 m inside; the start; the last bend); on the straights ZE1 is as good as YT1b. Near a gate a metre costs 3.5, half a second is a gate more, worth 3 |
| ZE4 | ZE3 with the final gate 0.6 m wide (0.85): a metre costs 5 | miss 0.49 -> 0.38, worst tenth 1.21 -> 1.0, laps 16 s, crashes the same (ZD2 failed with the rush at the finish, now gone) | miss 0.31, worst tenth 0.86, crashes 8 %, laps 16.9 s: right, and better than hoped. Hold 0.30 -> 0.20, restless 23 -> 15 %, lap turning 1.71. Level with YT1b (1800M steps, 18.6 s laps) in 1000M |
| (firmware) | ZE3, 12 laps, 12 acro tests | | miss 0.70 / 1.47 (0.80 / 1.64), hold 0.34 (0.46), lap turning 2.03 (2.80, clear); hover turning 0.60 (0.51) and yaw 1.32 (1.12) behind, neither clear; laps 15.1 s (13.7) |
| ZE4b | ZE4 again, another seed | miss within 0.05 m of ZE4's, hold within 0.05, crashes under 11 %, yaw anywhere within 0.1: is it the recipe or the seed? | miss 0.34 / 0.74, hold 0.26, laps 17.0 s, crashes 12 %, yaw 4.66 (4.81), restless 17 %: the recipe, not the seed (crashes and hold just outside what I allowed) |
| (firmware) | ZE4, 12 laps, 12 acro tests | | better than fm4 on every lap score but the time: miss 0.53 / 1.27 (0.80 / 1.64), hold 0.33 (0.46), hover motors 0.21 (0.37), hover turning 0.41 (0.51), lap turning 1.95 (2.80), lap motors 0.71 (0.75); laps 16.7 s (13.7). Clear lap by lap: miss, hold, hover motors, lap turning, roll. Yaw behind: 1.42 (1.12) |
| (look) | yaw: more weight on it? | | tried in the last round (YK, YS: 7-16 for 5): no better in the training simulator, pitch worse, two runs broken. From run to run the firmware's yaw is 1.04-2.1 |
| ZF1 | ZE4 with 1250M of tightening for 750M (1500M in all) | the polish again: crashes 8 -> 6 %, restless 15 -> 10 %, hold 0.20 -> 0.17; miss as it is (0.31); laps 16 s; yaw 4.8 -> 4.5 | crashes 6.7 %, restless 9.8 %, yaw 4.43, miss 0.33 (worst tenth 0.86 -> 1.03), laps 14.3 s: right, quicker than thought (the low costs last longer too, and speed is learnt there); hold 0.22: no better |
| (firmware) | ZE4b, 12 laps, 12 acro tests | | miss 0.59 / 0.89, acro 8.3 deg/s (14.3), yaw 1.15 (1.12), laps 14.4 s; hover turning 0.74 (0.51), clearly worse; one lap never left the start |
| (look) | the lap that hung (`tools/stall.py`) | | a gate counts when its plane is crossed forwards; gate 1 is 1.8 m from the start, and once past its plane without the credit a policy may hover there for good. In 300 laps of the training simulator (30 s): fm4 11, ZE1 18, YT1b 3, ZE4 5, ZE4b 0 |
| (firmware) | ZE4, 24 laps, 24 acro tests | | holds up on tests it was not chosen on: miss 0.54 / 1.28 (0.80 / 1.83), hold 0.39 (0.44), hover motors 0.22 (0.38), hover turning 0.41 (0.55), lap turning 1.99 (2.78); laps 16.1 s (13.4); yaw 1.52 (1.21), clearly worse |
| (firmware) | ZF1, 12 laps, 12 acro tests | | better on every lap score it flies, but 3 of 12 laps never leave the start (hovering 1.5 m short of gate 1): out. Yaw 1.49 (1.12) |
| (look) | why: what leaving the start is worth to the trainer (`tools/worth.py`) | | the discount sees 0.9 s. With a 0.6 m gate the first bends, missed by 0.7-0.8 m, pay less than nothing: leaving is worth -1.39 (ZE4), -1.17 (ZF1), -1.42 (ZE1) against -0.88 for staying; YT1b -0.76 and ZE3 -0.55 leave. The cost of time is the same either way. A longer horizon does not mend it (0.99: -2.6 against -2.0): no run spent |
| ZG1 | ZE4 with 1.25 more for every gate at the same 5 a metre: `env.w_alive` 4.25, a gate of 0.85 m, floor -2.1, `TS_HOLD` 2.1 (the hold's pay as it was) | leaving is worth more than staying; no hang in 24 firmware laps; laps 17 -> 15 s, miss 0.31 -> 0.35 | wrong: more hangs (12 of 300 at gate 1; ZE4 5), it takes the second bend wider (1.0 m); miss 0.40, laps 15.9 s, yaw 4.40 |
| (correction) | the row "why" above left out the progress pay (`env.w_pos`, 0.2 a metre: +0.6) | | leaving is worth more than staying for all of them: by 0.08 (ZE4), 0.3 (ZE4b, ZF1), 0.45 (ZG1), 0.7 (YT1b), 0.95 (ZE3). The hang is not what the reward asks for; the pull away from it is weak. ZG1 says that is not all of it |
| ZG2 | ZE4 with twice the progress pay (`env.w_pos` 0.4) | hangs in the training simulator 5 -> 0-1 of 300 and `stuck1` under 0.5 % in the last evaluations; laps 17 -> 14 s; miss 0.31 -> 0.36 | hangs 5 -> 2 at gate 1 (2 more at gate 2), `stuck1` 0.6 %, laps 13.9 s: right; miss 0.40 / 0.96, hold 0.31, crashes 13 %: more than I allowed. A trade, not a gain |
| (retraction) | the rows "why" and "correction" took acro's discount (0.9772); the waypoints have their own, 0.9975 (`setup.sh`, `PUF_GAMMA2`) | | with it leaving beats staying by 7 to 18 for every policy. The reward never asked for the hang: it is a rare place the policy has not learnt to leave |
| (look) | yaw: does a policy that pushes back harder leave less of it? (`tools/yawgain.py`, 15 policies on the firmware) | the offset is a disturbance over the gain: fewer deg/s with more gain | wrong: the correlation is -0.14 |
| (firmware) | ZG2, 12 laps, 12 acro tests | | every lap finished; miss 0.82 / 1.35 (0.80 / 1.64) and hold 0.61 (0.46), clearly worse: out. ZE4's settings stay |
| (look) | the mean of a run's last 3-4 checkpoints | the yaw's offset is the last updates' wobble and averages out | wrong: yaw 4.81 -> 4.84, the rest the same |
| (look) | the yaw error at rest by frequency (`tools/yawspec.py`; three windows of 2 s each, so a hint only) | | two kinds: ZE4, ZG1 shake at 6-12 Hz (2.7-3.0 deg/s rms; fm4 1.7), ZF1, ZC1 are off below 1.5 Hz. 1 deg/s off costs a sixth of the yaw pay |
| ZH1 | ZE4 with the yaw pay sharpening as the gate narrows (`TS_MAN_YS_END` 0.04 for 0.1 rad/s; new, in pufferl.cu) | in the training simulator yaw 4.8 -> 4.4, median 1.35 -> 1.1; on the firmware 1.42 -> under 1.1; roll and pitch up to 2 deg/s worse, laps as they are | yaw 4.59, median 1.27: a little better, far less than hoped; laps the smoothest yet (turning 1.53, motors 0.92), miss 0.33 / 0.73, 18.5 s |
| (firmware) | ZH1, 12 laps, 12 acro tests | | the best laps yet, better than fm4 on all seven: miss 0.53 / 1.03 (0.80 / 1.64), hold 0.37 (0.46), hover motors 0.16 (0.37), hover turning 0.32 (0.51), lap turning 1.78 (2.80), lap motors 0.57 (0.75); 16.7 s (13.7). One lap waited 19 s at gate 2. Yaw 1.31 (1.12): behind, not clearly |
| ZH1b | ZH1 again, another seed | the laps as good (miss within 0.05 m, hold within 0.05), smooth again; yaw on the firmware 1.1-1.4 | miss 0.30 / 0.89, no hang, yaw median 1.23 (fm4's); hold 0.29 |
| (firmware) | ZH1, 24 laps, 24 acro tests; ZH1b, 12 and 12 | | ZH1 holds up: better than fm4 on all seven lap scores, six of them clearly (hold not); but it waited 11-26 s near the first gates on 3 of 24 laps; yaw 1.51 (1.21). ZH1b: miss 0.62 / 0.93, lap turning 1.58, but hold 0.54 (0.46), hover turning 0.74 (0.51), yaw 1.52 (1.12). From seed to seed miss, lap turning, motors and roll repeat; hold and the hover's turning do not (ZE4b the same) |
| (look) | the firmware's yaw gap: where is it? | | all of it in errors of 1-3 deg/s. In the training simulator every policy holds yaw as well as fm4 on the nominal airframe (median 1.05-1.21, `tools/nomyaw.py`): no reward can close it |
| (look) | is it the FC's delay? (nominal airframe, a fixed 0 / 3 / 6 / 8 ms) | the firmware's order appears with the delay | wrong: the correlation falls from 0.77 (0 ms) to 0.18 (8 ms). But at 8 ms the policies from scratch shake: median 3-9 deg/s; fm4 2.7; those trained with the delay 1.5. The FC's is 5.9 ms: little room |
| ZI1 | ZH1 with 0-8 ms of delay in training (`exe=puffer_late`; ZB2 had 5-9) | yaw at 8 ms 4.8 -> under 2; on the firmware pitch 21.6 -> 24 at most and the laps still better than fm4's on every score | right on both: nominal yaw at 8 ms 1.45 (ZH1 4.76, fm4 2.65). In the training simulator with the FC's 5-9 ms it beats fm4 on every score, yaw shaking on 3.7 % of the airframes (fm4 26, ZH1 36). Firmware, 12 acro tests: yaw 1.12 (1.12), pitch 19.7 (25.3), roll 11.1 (16.5); 8 laps: miss 0.65 / 1.25, hover motors 0.19, laps 14.9 s, but hold 0.59 (0.46). Without the delay it crashes more: 15 % (10) |
| ZI2 | ZI1 with the hold's pay 4 for 3 (`TS_HOLD`) | hold in the training simulator 0.24 -> 0.18, on the firmware 0.59 -> 0.4; the rest as it is | hold 0.25: wrong; crashes without the delay 15 -> 9 %; miss 0.43. Firmware, 12 laps: 3 never leave the start, 3 touch the ground: out. The dearer hold makes a policy hold where it should go |
| (firmware) | ZI1, 24 laps, 24 acro tests | | no lap lost, no long wait; better than fm4 on miss 0.64 / 1.33 (0.80 / 1.83), hover motors 0.18 (0.38), hover turning 0.44 (0.55), lap turning 2.10 (2.78), lap motors 0.74 (0.76), roll, pitch; hold 0.63 (0.44) clearly worse, a steady offset of 0.6 m, 0.3 of it height; yaw 1.32 (1.21), not clearly |
| ZI1b | ZI1 again, seed 3 (chosen beforehand) | the delay result repeats: yaw at 8 ms under 2, shaking under 6 %, firmware yaw 1.1-1.4; the hold another offset, 0.3-0.6 m | right: yaw at 8 ms 1.46, shaking 2.6 %, firmware yaw 1.11 (1.12); hold 0.40 (0.46) on 8 laps. But miss 0.79 / 1.89 (0.79 / 1.67) and one lap hung at the start: no better than ZI1 |
| (look) | the hang, found (`tools/approach.py`) | a lap started as the firmware does (hovering 5.5 m off, to the start, then the course) hangs in the training simulator too | right: ZF1 44 of 240 and ZI2 30 (both 3 of 12 on the firmware), ZE4 13, ZI1b 11, ZH1 9, ZE4b 2, YT1b 1, ZI1 and fm4 0. Started at the start point, as every training course is: 0-9. Training never showed the approach |
| ZJ1 | ZI2 with half of the hover-to-hover courses begun 2-8 m from the home (`GATE_P_APPR` 0.5, new) | hangs with the approach 30 -> 0-2 of 240, none on the firmware; the rest as ZI2: miss 0.43, hold 0.25, yaw at 8 ms under 2 | wrong: with the approach 30 -> 16, but started at the start 2 -> 13: as many as before. The rest good: miss 0.36, crashes with the delay 8 % (13), yaw at 8 ms 1.45. (The option stays, off by default) |
| (firmware) | ZJ1, 24 laps, 24 acro tests | | no lap lost, three waits of 10-15 s; miss 0.65 / 1.43 (0.80 / 1.83), lap turning 1.72 (2.78), lap motors 0.69 (0.76): clearly better; hold 0.47 (0.44), hover motors 0.23 (0.38), hover turning 0.38 (0.55): no clear difference lap by lap; yaw 1.63 (1.21) clearly worse; laps 17.3 s |
| (look) | is it the network's memory that hangs? (`WIPE`: cleared every 10 / 4 s) | a hanging airframe comes free | wrong: ZF1 44 -> 43 / 35 of 240 |

**Where it stands (12-31, 24 runs, $0.62).** None beats fm4 on every score but the lap time. Over 24 laps and 24 acro tests on the firmware:

| | fm4 | ZE4 | ZH1 | ZI1 | ZJ1 |
|---|---|---|---|---|---|
| miss, typical / worst tenth (m) | 0.80 / 1.83 | 0.54 / 1.28 | 0.52 / 1.02 | 0.64 / 1.33 | 0.65 / 1.43 |
| hold (m) | 0.44 | 0.39 | 0.37 | **0.63** | **0.47** |
| hover: motors (/s), turning (rad/s) | 0.38, 0.55 | 0.22, 0.41 | 0.16, 0.33 | 0.18, 0.44 | 0.23, 0.38 |
| lap: turning, motors | 2.78, 0.76 | 1.99, 0.71 | 1.81, 0.57 | 2.10, 0.74 | 1.72, 0.69 |
| acro: roll, pitch (deg/s) | 17.2, 28.0 | 9.0, 23.2 | 9.3, 27.3 | 10.4, 24.9 | 10.0, 26.3 |
| acro: yaw | 1.21 | **1.52** | **1.51** | **1.32** | **1.63** |
| longest wait near the first gates (s) | under 5 | 5 | 26 | 7 | 15 |
| lap time (s) | 13.4 | 16.1 | 17.1 | 14.6 | 17.3 |
| yaw shaking at the FC's delay, training simulator (% of airframes) | 26 | 43 | 36 | 3.7 | 2.6 |
| hangs at the start, 480 laps of `approach.py` | 9 | 22 | 12 | 0 | 29 |

What each setting does: the warm-up's length brings speed; the tightening phase after it polish; the miss charged down to -3 fewer wide misses; a crash at 32 no rush into the ground at the finish; a gate of 0.6 m precision; the yaw pay sharpening at the end smoother laps, not a better yaw on the firmware; 0-8 ms of delay a yaw that does not shake; a dearer hold (4) more hangs.
Open: the hang near the first gates (not the reward, not the memory, not only the start), and 0.1-0.4 deg/s of yaw that only the firmware shows.

## Is it the sharing? (12-31, afternoon)

After a look at the literature: the papers train the critic as a network of its own, mostly one a task, and compare a joint policy with single-task ones. Here the value is one output of the policy's own
96-unit network, and no single-task policy was ever trained past 100M steps. A specialist below gets what its task gets in a joint run, no more: 2048 airframes, minibatches of 16384, 500M steps
(warm-up 125M), so as many updates and as many samples of its task as in ZI1.

| run | change | prediction | result |
|---|---|---|---|
| ZK1 | ZI1's recipe, laps only (`env.man_p_acro=0`) | sharing costs the laps a little: miss 0.39 -> 0.34, laps 14.6 -> 14 s; hold (0.24) and the waits near the first gates as they are, so those are not from sharing | right on the hold and the hang, wrong on the miss. 240 laps, ZI1 / ZI1b / ZK1: miss 0.39 / 0.50 / 0.38, hold 0.24 / 0.23 / 0.29 (with the FC's delay 0.25 / 0.27 / 0.34), crashes 15 / 12.5 / 6 % (13 / 13 / 13 % with the delay), laps 14.6 / 14.1 / 13.6 s, lap motors 1.27 / 1.25 / 0.99. It hangs at the start too: 2 of 240 with the approach, 3 without (ZI1 0 and 0, ZI1b 11 and 6). So sharing costs the laps about a second and some motor noise, not the hold, not the hang |
| ZK2 | ZI1's recipe, acro only (`env.man_p_acro=1`) | roll and pitch 5-10 % better; yaw as it is (1.1 at no delay, 1.3 on the firmware) | half right: roll 41.9 (ZI1 / ZI1b 46.1 / 44.5), pitch the same (73.9; 74.1 / 74.0). Yaw is worse, not equal: mean 9.4 (5.1 / 5.0), twice as far off at every size of command, 19 of 96 flights beyond 15 deg/s (2 / 2); median 1.42 (1.28 / 1.30). The laps teach the network yaw |
| (firmware) | ZK2 on 12 acro tests, beside ZI1 on the same | | roll 6.2 (11.1), pitch 19.6 (19.7), yaw 3.04 (1.12): the yaw is worse there too |
| (firmware) | ZK1 on 12 laps, beside ZI1 on the same | | one lap hung at gate 1; miss 0.85 / 1.13 (0.65 / 1.26), hold 0.48 (0.59), hover turning 0.57 (0.46), laps 11.4 s (14.9): faster, not better |
| ZL1 | ZI1 (joint, 1000M) with a critic of its own a task: 2 x 256, on the simulator's true state, nothing of it in the policy's network (`exe=puffer_sep`) | half of what the specialists gain comes back; if they gain nothing, this gains nothing | wrong, and the best run so far although the specialists gained little. Training simulator, ZI1 / ZI1b / ZL1: hold 0.24 / 0.23 / 0.15, hover turning 0.43 / 0.37 / 0.27, hover motors 0.61 / 0.69 / 0.50, crashes 15 / 12.5 / 8 %, laps 14.6 / 14.1 / 13.4 s, roll 46.1 / 44.5 / 40.7, yaw median 1.28 / 1.30 / 1.23, miss 0.39 / 0.50 / 0.38. Yaw at 8 ms 1.42, shaking 2.6 %. Worse: the worst tenth of misses 1.31 (ZI1 1.03), lap turning 2.47 (2.03). Hangs: 0 of 240 with the approach, 5 without. Trains at 1.0M steps/s, not 1.7M (17 minutes). One seed; which part does it (apart, wider, a task each, the true state) is not known |
| (firmware) | ZL1, 24 laps, 24 acro tests | | the first to beat fm4 on every score, lap time too; no lap lost, no long wait. Clear lap by lap: hold, hover motors and turning, lap turning and motors, roll. Not clear: miss, lap time, pitch; yaw is a tie (median difference 0.00) |

**Where it stands (12-31, afternoon: 3 runs, $0.12).** Firmware, 24 laps and 24 acro tests:

| | fm4 | ZI1 | ZL1 |
|---|---|---|---|
| miss, typical / worst tenth (m) | 0.80 / 1.83 | 0.64 / 1.33 | 0.72 / 1.54 |
| hold (m) | 0.44 | 0.63 | 0.27 |
| hover: motors (/s), turning (rad/s) | 0.38, 0.55 | 0.18, 0.44 | 0.17, 0.27 |
| lap: turning, motors | 2.78, 0.76 | 2.10, 0.74 | 2.59, 0.62 |
| lap time, slowest lap (s) | 13.4, 24.3 | 14.6, 19.6 | 11.8, 15.8 |
| acro: roll, pitch, yaw (deg/s) | 17.2, 28.0, 1.21 | 10.4, 24.9, 1.32 | 6.2, 22.1, 1.09 |

What held the runs back was the critic, not the two tasks: the specialists, with the same shared critic, hold and hang as the joint policy does, and acro alone turns out worse in yaw. All the reward tuning before was done
on a critic that was one output of the policy's own 96-unit network. (So the earlier verdicts on reward weights may not carry over to this one.)
Open: a second seed; which part of the critic does it; the wide misses (training simulator, worst tenth 1.31 to ZI1's 1.03); 5 of 480 laps still hang at the start there; the elevons step 30 % more in acro than ZI1's.


## The elevons' recoil (01-01, after ZL1's first flight)

ZL1 flew well (acro, two returns home), but its elevons chatter: 9-13 deg rms at 18-20 Hz in acro, 10 deg at 15 Hz hovering; in the training simulator 1-2 deg, on no airframe as on the plane. What the simulator
lacks is the body's recoil when the elevons speed up (`plant.h`, `TS_DR_RECOIL`). Fitted to acro and hover together it comes closest: misfit 2.0 (a flexible mount 6.0, neither 18.7), pitch 0.02-0.10 (mostly 0.02-0.05), roll
0.001-0.03 rad/s per rad/s. The elevon's mass from the CAD gives 0.13 at 3.3 g: the same order, 2-6 times as much; not weighed. Trained with pitch 0-0.10, roll 0-0.03: ZL1 then chatters over 4 deg on 75 % of the airframes
(25 % at the plane's 14-24 Hz), 9 % without. Traps: a first version made the body's rate follow the elevons' angle, not their rate (`x[13]`, `x[14]` are degrees); it fitted nearly as well and meant nothing.
In acro the motors flip at half the policy's rate, in the simulator too: `PUF_TV` only acted on the waypoints. `PUF_TV_MAN` is the same cost in acro. New scores in `ev.py`: `acro_mot` (a motor's duty, moved per second), `acro_chat`
(elevons together, deg rms faster than 0.1 s, median; `acro_chat90` the worst tenth). The evaluators now have the FC's delay and the recoil: older tables are not comparable. 240 laps on the new ones:

| | crashed | lap (s) | miss, typical / worst tenth | hold (m) | roll, pitch, yaw | acro motors | acro chatter, median / worst tenth |
|---|---|---|---|---|---|---|---|
| ZL1 | 12 % | 14.7 | 0.42 / 1.33 | 0.48 | 47, 95, 5.1 | 21.0 | 11.1 / 18.4 |
| ZI1 | 13 % | 14.8 | 0.37 / 0.98 | 0.68 | 51, 91, 5.7 | 12.8 | 7.6 / 14.5 |
| fm4 | 13 % | 12.2 | 0.48 / 1.44 | 0.61 | 56, 90, 5.8 | 13.7 | 5.2 / 9.0 |

| run | change | prediction | result |
|---|---|---|---|
| ZM1 | ZL1 with the recoil in training (`exe=puffer_rec`) and the motors' cost in acro (`PUF_TV_MAN=0.4`, the waypoints' own) | chatter 11 -> under 4 deg, motors 21 -> under 8; roll and pitch no worse than ZL1's on these airframes; yaw perhaps 10 % worse (it is steered by the motors); laps as ZL1's or a little slower | chatter right, the motors' cost far too dear. Chatter 11.1 -> 5.6 deg (not under 4; on 16 airframes fitted to the plane 11.9 -> 3.0, hovering 4.8 -> 1.3), motors 21.0 -> 0.9 a second: all but frozen, and the yaw with them: 5.1 -> 12.6 deg/s, at every size of command. Roll 47 -> 44, pitch 95 -> 82. The laps better on every score: crashed 12 -> 8 %, miss 0.42 / 1.33 -> 0.32 / 1.13, hold 0.48 -> 0.31 m, 14.3 s (14.7). On airframes without recoil it chatters more than ZL1 (6.6, 4.9). Not flown on the firmware: not one to flash |

How dear the motors' cost may be, from ZM1's checkpoints (it grows from 0.02 to 0.4 over the first 600M steps):

| steps | the cost then | acro motors (/s) | yaw (deg/s) | chatter (deg) |
|---|---|---|---|---|
| 250M | 0.07 | 5.9 | 6.6 | 5.7 |
| 374M | 0.13 | 4.2 | 6.6 | 5.7 |
| 499M | 0.24 | 2.5 | 7.3 | 5.4 |
| 624M | 0.4 | 1.4 | 10.1 | 6.0 |
| 1000M | 0.4 | 0.9 | 12.6 | 5.6 |

Up to 0.13 the yaw stood still while the motors calmed to a fifth of ZL1's; from 0.24 on it pays. Next, either a cost of 0.1 or more pay for the yaw (ZM2, below). (ZL1's yaw at 374M was 4.8 on the old evaluator, 4.2 at the end: some of the 6.6 is only youth.)
$0.083 with a machine that never started ($0.003) and 18 minutes of slow package downloads on the second.

**More pay for the yaw instead of a cheaper motor cost (Eric's choice).** In acro the motors' mean follows the stick, so all their movement is yaw: pay against cost is the whole trade. Acro's advantages are brought to spread 1, the cost is not, so the weight has a ceiling: the yaw is 12 % of the advantage's variance (each part's GAE with a fitted critic, on ZM1's own flights with exploration noise), and a weight k times as large pulls k / sqrt(0.88 + 0.12 k^2) as hard: x2 1.6, x3 2.0, x6 2.4, never over 2.9; roll and pitch fall to 0.8, 0.66, 0.40. Scored that way, ZM1's own checkpoints at the old weight and 0.4 come out with the frozen motors best, as happened; at x2 to x6 the one at 499M (yaw 6.8, motors 2.5).

| run | what | prediction | result |
|---|---|---|---|
| ZM2 | ZM1 with `TS_MAN_YW=15` (5 before) | yaw 12.6 -> 6.5-7.5 deg/s (ZL1 5.1), motors 2-4 a second, chatter as ZM1's; roll and pitch 5-10 % worse than ZM1's, laps the same. Risk: YK2a and YK3a (weights 10 and 16, one critic for both tasks) stuck at 15-20 deg/s of yaw: stop it if the yaw is over 15 at 250M | yaw right: 12.6 -> 6.7 deg/s (ZL1 5.1). Motors 1.7 a second (a little under what I said), chatter 5.6 -> 4.6 (on the plane-like airframes 3.0 -> 2.3, hovering 1.3 -> 0.5). **Roll wrong**: 44 -> 59 deg/s (ZL1 47), a third worse, not 5-10 %; pitch 82 -> 91 (ZL1 95). Laps a little behind ZM1's: crashed 11 % (8), miss 0.38 / 1.03 (0.32 / 1.13), hold 0.42 (0.31), 15.7 s (14.3). A rough start: with the motors' cost still at a twentieth the motors slammed (at their stops 52 % of the time at 250M, KL 0.030 for 0.012, 52 % of the laps crashed), gone by 500M |
| (firmware) | ZM2, 12 laps, 12 acro flights (24 tests) | | not one to flash over ZL1: acro 16.9 deg/s (ZL1 9.8 on the same flights, worse in 23 of 24 tests): roll 13.7 (6.2), pitch 35.5 (22.1), yaw 1.5 (1.1). The firmware's airframe has no recoil, so the calmer elevons do not show there. Laps close to ZL1's 24 (miss 0.73 / 1.26, hold 0.29 m, 12.1 s), but one of 12 never left the start (ZL1 0 of 24) |

What it says: pay and cost only matter as a ratio. Yaw x3 at a cost of 0.4 is the trade of yaw x1 at about 0.2, but takes a third of the pull from roll and pitch to get there; raising all three axes together is, with the advantages normalised, the same thing as a cheaper cost. From ZM2's checkpoints the best yaw is again in the middle of the ramp (499M: 5.3 deg/s with 5.9 a second). $0.050: setup in 5 minutes for 18, with apt's `--no-install-recommends`.

Hangs at the start (`approach.py`, 240 laps with the approach / 240 from the start): ZL1 0 / 5, ZM1 13 / 6, ZM2 8 / 1. On RTH that is a plane waiting, not crashing; it was none for ZL1 and comes back with both of these.

**A cheaper motor cost (Eric agreed).** The yaw's weight back at 5 and the cost a quarter: by the scale above twice ZM2's pull on the yaw, and roll and pitch keep theirs.

| run | what | prediction | result |
|---|---|---|---|
| ZM3 | ZM1 with `PUF_TV_MAN=0.1` (0.4) | yaw 5-6 deg/s (ZL1 5.1, ZM2 6.7), motors 3-5 a second (21, 1.7), roll and pitch as ZM1's (44 / 82), chatter under 6 deg, laps as ZM1's; on the firmware acro within 2 deg/s of ZL1's 9.8. The hangs at the start: no reason for them to go (ZM1 13 of 240, ZM2 8, ZL1 0) | roll and pitch right: 45.5 / 82; chatter right: 5.2 (on the plane-like airframes 3.3, hovering 1.0; ZL1 11.9 and 4.8); motors a little under: 2.6 a second. **Yaw wrong**: 7.3 deg/s over the random airframes, not 5-6 (ZM2 6.7), still rising as the cost came on; on the plane-like ones 2.7 (ZL1 2.3, ZM2 4.1, ZM1 3.6), where roll and pitch are ZL1's or better (14 / 25; 14 / 32). Laps between ZM1's and ZL1's: crashed 9 %, miss 0.34 / 1.30, 13.9 s, hold 0.46 |
| (firmware) | ZM3, 12 laps, 12 acro flights (24 tests), no recoil in that simulator | | wrong by 2: acro 13.9 deg/s (ZL1 9.8 on the same flights, 22 of 24 tests worse; ZM2 16.9), roll 9.3 (6.2), pitch 30.4 (22.1), yaw 2.1 (1.1). Every lap finished, none waited over 5 s; miss 0.85 / 1.81 (ZL1's 24 laps 0.72 / 1.54), hold 0.30, 14.0 s (11.8), lap turning 2.9 (2.6) |
| (firmware + recoil) | ZL1 and ZM3, 16 acro tests each with 0.035 (pitch) and 0.007 (roll), the log's (`SIM_RECOIL`, new in my copy of the simulator) | if the recoil is what the plane has, ZL1 loses there and ZM3 does not | right, and clear: ZL1 9.6 -> 16.7 deg/s (pitch 23 -> 41), ZM3 12.4 -> 9.5; ZM3 better in 15 of 16 tests (-7.2 +- 1.3), worse in 14 of the same 16 without. ZL1's motors flip there as on the plane (12.5 a second; ZM3 1.1). But its elevons shake by 2.6 deg at 25 Hz, the plane's by 9-13 at 18-20: the simulator stays milder. (The airframes fitted to the plane cannot be flown there: with a third of the pitch power Betaflight itself loses the take-off) |
| (firmware + recoil) | 12 laps each | | both finish every lap, no ground hit. ZM3 a little wider and slower: miss 0.88 / 1.72 (ZL1 0.72 / 1.36), 13.7 s (12.1), lap turning 2.8 (2.5), hold 0.28 (0.26), one wait of 7 s at the start; its hover calmer: motors 0.14 a second (0.28). **ZM3 is the one to fly next** for acro; its laps are no gain |

Start hangs (`approach.py`): ZM3 4 / 5 of 240 (ZL1 0 / 5). $0.053.
