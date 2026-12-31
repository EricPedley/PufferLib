#!/bin/bash
# acro_fw.sh SEED0 SEED1 ROOT...: firmware acro flights m-sSEED, two at a time, 2 tests each
cd ~/code/PufferLib5/ts_logs/joint/fw/sitl; a=$1; b=$2; shift 2; FL=0.020,0.008,1.9,0.67,-0.0000025,0.00009,0.00003,-0.00001
for r in "$@"; do for s in $(seq $a $b); do [ -s m-s$s.$r.f0.csv ] || echo "$r m-s$s acro $FL --tests 2 --seg 5 --recover 12 --seed $s"; done; done | xargs -P ${JP:-2} -L 1 ./run1.sh
