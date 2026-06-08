#!/bin/bash
# BundleS DF runner script with proper environment

export LD_LIBRARY_PATH="/home/ywl/miniforge3/envs/bundlesdf/lib:/home/ywl/BundleSDF/opencv/build/lib:/home/ywl/miniforge3/envs/bundlesdf/lib/python3.10/site-packages/h5py.libs:${LD_LIBRARY_PATH}"

# 清理无效的 LD_PRELOAD，避免启动时报错
unset LD_PRELOAD

export CUDA_HOME=/usr/local/cuda-12.8
export PYTHONPATH="/home/ywl/BundleSDF:/home/ywl/BundleSDF/BundleTrack/build:${PYTHONPATH}"

# 激活mamba环境
source /home/ywl/miniforge3/etc/profile.d/conda.sh
conda activate bundlesdf

# 运行脚本
python "$@"
