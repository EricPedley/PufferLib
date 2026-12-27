#!/bin/bash
# On the instance: dependencies and the joint trainer's build (/root/PufferLib5/puffer_joint)
cd /root/PufferLib5; mkdir -p /root/out local/lib
if [ ! -f /root/deps_ok ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq; apt-get install -y -qq python3 python3-pip clang ccache unzip curl rsync tmux libomp-dev libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev >/dev/null 2>&1
  pip3 install -q --no-cache-dir nvidia-nccl-cu12 nvidia-cudnn-cu12 numpy 2>&1 | tail -1
  which clang rsync python3 && touch /root/deps_ok
fi
NV=$(python3 -c "import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__path__[0]))")
ln -sf $NV/nccl/lib/libnccl.so.2 local/lib/libnccl.so; ln -sf $NV/cudnn/lib/libcudnn.so.9 local/lib/libcudnn.so
{ echo "export CPATH=$NV/nccl/include:$NV/cudnn/include"
  echo "export LIBRARY_PATH=/root/PufferLib5/local/lib:$NV/nccl/lib:$NV/cudnn/lib:/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs"
  echo "export LD_LIBRARY_PATH=$NV/nccl/lib:$NV/cudnn/lib"; echo "export PATH=/usr/local/cuda/bin:\$PATH"; } > local/env.sh
source local/env.sh
python3 ocean/tailsitter/gen_gpu.py && python3 ocean/tailsitter/gen_wp_gpu.py
JF="-DTS_WIND_OBS -DTS_GATE -DTS_GATE_PROC -DWP_NOSPEED -DWP_FINE -DTS_DR_SIDESLIP -DTS_JOINT -DTS_BC -DPUF_BC_COL=71 -DPUF_GAMMA2_COL=25 -DPUF_GAMMA2=0.9975f -DPUF_LAMBDA2=0.976f"
b() { NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math $JF $2" ./build.sh tailsitter $1 --cu --float > build_$1.log 2>&1; grep -E "error|undefined|Built" build_$1.log | sort -u | head -20; }
[ -n "$NO_JOINT" ] || b puffer_joint -DTS_DR_FLIGHT &      # the randomization from the flight log
[ -n "$NO_OLD" ] || b puffer_joint_old "" &            # the same task on the old randomization (reference scores)
COURSES="-DGATE_P_DENSE=0.6f -DGATE_P_HOVER=0.4f -DGATE_P_H2H=0.5f -DGATE_HOME_MIN=3.0f -DGATE_HOME_MAX=6.0f"     # finetune2.py: the flown missions' gate spacing, more standing starts
[ -z "$LOW" ] || COURSES="$COURSES -DTS_DR_THRUST -DGATE_GROUND_LOW ${EST:+-DGATE_EST}"     # finetune3.py: thrust 0.68-1.5x, the ground close below the lowest gate
HOLD="-DTS_DR_FLIGHT -DGATE_HOLD_SHARP=${SHARP:-1.0f} -DGATE_HOLD_RATE=2.0f -DGATE_P_FIN=0.3f $COURSES"     # finetune.py: a hover score worth racing's
[ -z "$HOLDS" ] || { b puffer_hold "$HOLD" & until [ -f raylib-5.5_linux_amd64/lib/libraylib.a ]; do sleep 1; done; sleep 2; b puffer_raw "$HOLD -DPUF_FIXED_LOGSTD=-1.9f -DPUF_FIXED_LOGSTD2=-2.12f" & }    # exploration noise 0.15 (elevons), 0.12 (motors)
gcc -O3 -march=native -ffast-math -fno-finite-math-only -w ${LOW:+-DTS_DR_THRUST} -DTS_DR_FLIGHT -DTS_JOINT -DTS_WIND_OBS -DWP_NOSPEED -DWP_FINE -DTS_DR_SIDESLIP -Iocean/tailsitter ts_cloud/joint/gate_cpu.c -o /root/gate_cpu -lm
for e in jc:-DTS_DR_FLIGHT jco:; do gcc -O3 -march=native -ffast-math ${e#*:} -Iocean/tailsitter ts_joint_cpu.c -o /root/${e%%:*} -lm; done
wait; [ -z "$HOLDS" ] || { [ -x puffer_hold ] && [ -x puffer_raw ] && [ -x /root/gate_cpu ]; } && touch /root/out/built
