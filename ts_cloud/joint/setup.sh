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
b puffer_joint -DTS_DR_FLIGHT &      # the randomization from the flight log
b puffer_joint_old "" &            # the same task on the old randomization (reference scores)
for e in jc:-DTS_DR_FLIGHT jco:; do gcc -O3 -march=native -ffast-math ${e#*:} -Iocean/tailsitter ts_joint_cpu.c -o /root/${e%%:*} -lm; done
wait; touch /root/out/built
