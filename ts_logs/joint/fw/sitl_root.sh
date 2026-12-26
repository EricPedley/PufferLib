#!/bin/bash
# sitl_root.sh NAME DATA.c: SITL with this network's weights -> roots/NAME (use as SIMITL_ROOT)
cd "$(dirname "$0")" || exit 1; set -e
D=SimITL/extern/betaflight/src/main/flight/rnn_policy_data.c
cp "$2" $D
nice -n 15 cmake --build SimITL/build/linux -j2 --target simitl-wing > logs/sitl_$1.log 2>&1
mkdir -p roots/$1/build/linux/tools; cp -a SimITL/build/linux/tools/simitl-wing roots/$1/build/linux/tools/
T=roots/$1/build/linux/tools/simitl-wing; cp SimITL/build/linux/src/libSimITL.so $T/
mv $T/simitl-wing $T/simitl-wing.bin   # (its own library beside it, not the build folder's)
printf '#!/bin/bash\nd="$(dirname "$(readlink -f "$0")")"; LD_LIBRARY_PATH="$d" exec -a simitl-wing "$d/simitl-wing.bin" "$@"\n' > $T/simitl-wing; chmod +x $T/simitl-wing
cp "$2" roots/$1/rnn_policy_data.c; cp rnn_policy_data_jF3.c $D; echo "roots/$1"
