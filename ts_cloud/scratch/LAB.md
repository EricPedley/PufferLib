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
| ZD3 | ZD1 with twice the cost of turning (`env.w_rate` 0.0004) | laps 13 -> 16-17 s, miss 0.59 -> 0.35 m, worst tenth 2.0 -> 1.3, lap turning 2.5 -> 1.8; the hover as it is | |
