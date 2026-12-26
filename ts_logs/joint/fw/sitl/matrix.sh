#!/bin/bash
# matrix.sh "ROOTS" "SEEDS" TAG SIM_FLIGHT: acro tests, two SITLs at a time
cd "$(dirname "$0")"; for s in $2; do for r in $1; do echo "$r $3s$s acro $4 --tests 2 --seg 5 --recover 12 --seed $s"; done; done | xargs -P 2 -L 1 ./run1.sh
