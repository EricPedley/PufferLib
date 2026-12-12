#!/bin/bash
# A Protein sweep on a rented GPU (vast.ai, args mode: this script's stdout is the container log).
# Run on the instance as:  curl -s $BASE/job_sweep.sh | BASE=$BASE bash
# with $BASE/job.env (from launch.sh) setting:
#   BUILD_FLAGS  e.g. "-DTS_WIND_OBS -DTS_GATE -DTS_GATE_PROC -DWP_NOSPEED"
#   SWEEP_ARGS   ./puffer_gate sweep arguments (see ts_gate_sweep.sh); $PWD is the repo there
#   INIT         (optional) a policy file in $BASE (warm start: --base.load_model_path=$PWD/$INIT)
#   COURSES      (optional) a courses file in $BASE (TAILSITTER_COURSES)
#   TOP          (optional, 7) checkpoints of the best this many trials to return
# Re-entrant: an interruptible instance restarted after a preemption reruns this; every stage
# skips if done.  A sweep cannot resume (Protein keeps its state in memory): a restart starts it
# over, keeping the trials so far in sweep.log.N.  A finished sweep only re-prints its results.
# Results go back in the log (no credentials on the box): progress lines, then the checkpoints
# as base64 between =====CKPTS_BEGIN===== / =====CKPTS_END===== in lines of 400 (vastai logs
# cuts lines at 500 characters and cannot serve much more than ~10K lines).
say() { echo "[run $(date -u +%H:%M:%S)] $*"; }
: "${BASE:?BASE (the bucket URL) is required}"
cd /root && curl -s -o job.env "$BASE/job.env" && source job.env
say start
if [ ! -x /root/PufferLib5/puffer_gate ]; then
  export DEBIAN_FRONTEND=noninteractive
  say apt; apt-get install -y -qq python3 python3-pip clang ccache unzip libomp-dev libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev >/dev/null 2>&1
  say "apt done: $(which clang python3 pip3 | tr '\n' ' ')"
  pip3 install -q nvidia-nccl-cu12 nvidia-cudnn-cu12 2>&1 | tail -2; say pip done
  cd /root && curl -s "$BASE/src.tar.gz" | tar xz; say src done
  cd /root/PufferLib5
  [ -n "$COURSES" ] && mkdir -p ocean/tailsitter/courses && curl -s -o "ocean/tailsitter/courses/$COURSES" "$BASE/$COURSES"
  [ -n "$INIT" ] && curl -s -o "$INIT" "$BASE/$INIT"
  say "downloaded: $(ls -la ocean/tailsitter/courses/$COURSES $INIT 2>/dev/null | awk '{print $9, $5}' | tr '\n' ' ')"
  NV=$(python3 -c "import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__path__[0]))")
  mkdir -p local/lib; ln -sf $NV/nccl/lib/libnccl.so.2 local/lib/libnccl.so; ln -sf $NV/cudnn/lib/libcudnn.so.9 local/lib/libcudnn.so
  { echo "export CPATH=$NV/nccl/include:$NV/cudnn/include"
    echo "export LIBRARY_PATH=/root/PufferLib5/local/lib:$NV/nccl/lib:$NV/cudnn/lib:/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs"
    echo "export LD_LIBRARY_PATH=$NV/nccl/lib:$NV/cudnn/lib"
    echo "export PATH=/usr/local/cuda/bin:\$PATH"; } > local/env.sh
  python3 ocean/tailsitter/gen_gpu.py && python3 ocean/tailsitter/gen_wp_gpu.py
  say building; source local/env.sh
  NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math $BUILD_FLAGS" \
    ./build.sh tailsitter puffer_gate --cu --float > build.log 2>&1
  grep -iE "undefined reference|cannot find|error|Built" build.log | sort -u | head -25 | sed 's/^/[build] /'
  [ -x puffer_gate ] || { say BUILD_FAILED; sleep infinity; }
fi
cd /root/PufferLib5; source local/env.sh
[ -n "$COURSES" ] && export TAILSITTER_COURSES=$PWD/ocean/tailsitter/courses/$COURSES
if [ ! -f /root/finished ]; then
  [ -f sweep.log ] && mv sweep.log sweep.log.$(date +%s)
  say "sweep starting"
  # each trial's parameters, from its command line while it runs
  ( while sleep 10; do ps -eo args | grep "puffer_gate train" | grep -v grep | while read -r l; do
      id=$(echo "$l" | grep -o -- '--base.run_id=[^ ]*' | cut -d= -f2); [ -n "$id" ] || continue
      grep -q "^$id " /root/params.txt 2>/dev/null && continue
      echo "$id $(echo "$l" | grep -oE -- "--($(echo "$SWEEP_ARGS" | grep -o 'sweep.only=[^ ]*' | cut -d= -f2 | tr ',' '|' | sed 's/\./\\./g'))=[^ ]*" | sed 's/^--//' | tr '\n' ' ')" >> /root/params.txt
    done; done ) &
  CAP=$!
  ( while sleep 300; do say "progress: $(grep -c '^sweep run=' sweep.log) trials done; last: $(grep '^sweep run=' sweep.log | tail -1)"; done ) &
  PROG=$!
  eval ./puffer_gate sweep $SWEEP_ARGS > sweep.log 2>&1
  say "sweep ended (exit $?)"; kill $CAP $PROG; pkill -f "puffer_gate train"; touch /root/finished
fi
echo "=====RESULTS_BEGIN====="; grep '^sweep run=' sweep.log; echo "=====PARAMS====="; cat /root/params.txt; echo "=====RESULTS_END====="
# the best trials' last checkpoints (run ids end in _<trial number, 4 digits>)
mkdir -p /root/top; rm -f /root/top/*
for r in $(grep '^sweep run=' sweep.log | sort -t= -k3 -rn | head -${TOP:-7} | sed -E 's/sweep run=([0-9]+) .*/\1/'); do
  id=$(printf "%04d" $r); d=$(ls -d checkpoints/tailsitter/*_${id} 2>/dev/null | sort | tail -1); [ -n "$d" ] || continue
  c=$(ls $d | sort | tail -1); cp $d/$c /root/top/run${id}_$c
done
echo "=====CKPTS_BEGIN====="; tar czf - -C /root top | base64 -w 400; echo "=====CKPTS_END====="
say DONE
sleep infinity
