#!/bin/bash
# On the instance: dependencies, the trainer with the fitted aerodynamics (./puffer_scratch, and one built with "$1" as $2),
# the lattice evaluators.  No teacher, no fixed noise: the policy starts from random weights.
# (RTX 50 cards fly the gates wrongly from the first step -- the same code and seed, 5.5 m of miss for 1.15 -- and learn badly: not used, not explained)
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q 'RTX 50' && { echo 'an RTX 50 card'; exit 1; }
cd /root/PufferLib5; mkdir -p /root/out /root/ck local/lib
if [ ! -f /root/deps_ok ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq; apt-get install -y -qq python3 python3-pip clang ccache unzip curl rsync libomp-dev libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev >/dev/null 2>&1
  pip3 install -q --no-cache-dir --no-deps nvidia-nccl-cu12 nvidia-cudnn-cu12 numpy 2>&1 | tail -1
  which clang rsync python3 && touch /root/deps_ok
fi
NV=$(python3 -c "import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__path__[0]))")
ln -sf $NV/nccl/lib/libnccl.so.2 local/lib/libnccl.so; ln -sf $NV/cudnn/lib/libcudnn.so.9 local/lib/libcudnn.so
{ echo "export CPATH=$NV/nccl/include:$NV/cudnn/include"
  echo "export LIBRARY_PATH=/root/PufferLib5/local/lib:$NV/nccl/lib:$NV/cudnn/lib:/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs"
  echo "export LD_LIBRARY_PATH=$NV/nccl/lib:$NV/cudnn/lib"; echo "export PATH=/usr/local/cuda/bin:\$PATH"; } > local/env.sh
source local/env.sh
python3 ocean/tailsitter/gen_gpu.py && python3 ocean/tailsitter/gen_wp_gpu.py
DR="-DTS_DR_FLIGHT -DTS_DR_THRUST -DTS_DR_SIDESLIP"
TASK="-DTS_JOINT -DTS_WIND_OBS -DTS_GATE -DTS_GATE_PROC -DWP_NOSPEED -DWP_FINE -DGATE_GROUND_LOW -DGATE_EST -DGATE_P_DENSE=0.6f -DGATE_P_HOVER=0.4f -DGATE_P_H2H=0.5f -DGATE_HOME_MIN=3.0f -DGATE_HOME_MAX=6.0f -DGATE_HOLD_SHARP=0.5f -DGATE_HOLD_RATE=2.0f -DGATE_P_FIN=0.3f"      # fm4's (-DGATE_P_APPR=0.5f: courses that begin with an approach to the start, run ZJ1)
NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math -DTS_AERO_MLP -DPUF_GAMMA2_COL=25 -DPUF_GAMMA2=0.9975f -DPUF_LAMBDA2=${LAM:-0.976f} $DR $TASK $1" ./build.sh tailsitter ${2:-puffer_scratch} --cu --float > build.log 2>&1 &
# ... and with the FC's own time from the inputs to the outputs (exp.py exe=puffer_late)
NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math -DTS_AERO_MLP -DPUF_GAMMA2_COL=25 -DPUF_GAMMA2=0.9975f -DPUF_LAMBDA2=${LAM:-0.976f} $DR -DTS_DR_COMPUTE -DTS_COMPUTE_LO=0.0 -DTS_COMPUTE_HI=0.008 $TASK $1" ./build.sh tailsitter puffer_late --cu --float > build3.log 2>&1 &
# ... and with the critic that sees the true state
[ -n "$PRIV" ] && NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math -DTS_AERO_MLP -DPUF_GAMMA2_COL=25 -DPUF_GAMMA2=0.9975f -DPUF_LAMBDA2=${LAM:-0.976f} $DR $TASK -DTS_PRIV -DPUF_PRIV_COL=71" ./build.sh tailsitter puffer_priv --cu --float > build2.log 2>&1 || touch build2.log
# ... and that one with a critic of its own a task, 2 x 256, on the true state, no part of it in the policy's network (exp.py exe=puffer_sep)
NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math -DTS_AERO_MLP -DPUF_GAMMA2_COL=25 -DPUF_GAMMA2=0.9975f -DPUF_LAMBDA2=${LAM:-0.976f} $DR -DTS_DR_COMPUTE -DTS_COMPUTE_LO=0.0 -DTS_COMPUTE_HI=0.008 $TASK -DTS_PRIV -DPUF_PRIV_COL=71 -DPUF_SEP_CRITIC -DPUF_CRITIC_H=256 $1" ./build.sh tailsitter puffer_sep --cu --float > build4.log 2>&1 &
wait      # (the builds run side by side)
grep -hE "error|undefined|Built" build.log build2.log build3.log build4.log | sort -u | head -20
C="gcc -O3 -march=native -ffast-math -fno-finite-math-only -w $DR -DTS_JOINT -DTS_WIND_OBS -DWP_NOSPEED -DWP_FINE -Iocean/tailsitter"
$C ts_cloud/joint/gate_cpu.c -o /root/gate_cpu -lm && $C ts_joint_cpu.c -o /root/jc -lm && echo evaluators built
$C -DTS_AERO_MLP_CPU ts_cloud/joint/gate_cpu.c -o /root/gate_fit -lm && $C -DTS_AERO_MLP_CPU ts_joint_cpu.c -o /root/jc_fit -lm && echo quick evaluators built
# the machine stops itself 9 h from now if the laptop has not ended the rental
if [ ! -f /root/selfstop ]; then touch /root/selfstop
  setsid nohup bash -c 'sleep 32400; while :; do curl -s -o /dev/null -X PUT -H "Authorization: Bearer $CONTAINER_API_KEY" -H "Content-Type: application/json" -d "{\"state\":\"stopped\"}" "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"; sleep 60; done' > /dev/null 2>&1 < /dev/null &
fi
ls /root/PufferLib5/puffer_scratch /root/PufferLib5/puffer_late /root/PufferLib5/puffer_sep
