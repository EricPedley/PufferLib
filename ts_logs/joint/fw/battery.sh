#!/bin/bash
# battery.sh ROOT: the SITL checks of roots/ROOT (flashed firmware code + these weights), two at a time
cd "$(dirname "$0")/sitl"; r=$1
FL=0.020,0.008,1.9,0.67,-0.0000025,0.00009,0.00003,-0.00001       # as flown
SO=0.030,0.012,1.9,0.60,-0.0000025,0.00009,0.00003,-0.00001       # slower servo, more delay (Betaflight itself tumbles at the range's far corner)
ST=0.012,0.000,1.6,0.80,0,0.00003,0,0                            # quick servo
A="acro"; T="--tests 2 --seg 5 --recover 12"
{ for s in 2 3 4 5; do echo "$r m-s$s acro $FL $T --seed $s"; done
  for s in 6 7; do echo "$r soft-s$s acro $SO $T --seed $s"; echo "$r stiff-s$s acro $ST $T --seed $s"; echo "$r old-s$s acro - $T --seed $s"; done
  echo "$r lap-calm flight $FL --then-acro 8 --height 100"
  echo "$r lap-w4a flight $FL --w20 4 --wind-dir 30 --seed 2"
  echo "$r lap-w4b flight $FL --w20 4 --wind-dir 200 --seed 3"
  for s in 4 5 6; do echo "$r lap-w4s$s flight $FL --w20 4 --wind-dir $((s*70)) --seed $s"; done
  echo "$r lap-soft flight $SO"
  echo "$r lap-old flight -"; } | xargs -P 2 -L 1 ./run1.sh
