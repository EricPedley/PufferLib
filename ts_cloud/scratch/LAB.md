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
| ZB2 | ZB1 + the delay | shaking flights 30 % -> under 5 %, yaw under the delay 10 -> 6 deg/s; restless hovers fewer; roll/pitch 2-5 deg/s worse without the delay | |
