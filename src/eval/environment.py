"""Environment that vLLM and Transformers need on our cluster. Import this before torch, transformers or vllm.
Set CUDA_HOME, GCC_BIN and CUDA_MATH_INCLUDE to use other locations."""
import os, sys
from pathlib import Path

# vLLM (FlashInfer) compiles a CUDA module on first use: give it nvcc, GCC 13 and ninja.
HPC_SDK = "/opt/nvidia/hpc_sdk/Linux_x86_64/24.11"
CUDA_HOME = os.environ.setdefault("CUDA_HOME", HPC_SDK + "/cuda/12.6")
GCC_BIN = os.environ.get("GCC_BIN", "/opt/rh/gcc-toolset-13/root/usr/bin")
os.environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), GCC_BIN, CUDA_HOME + "/bin", os.environ["PATH"]])
# The HPC SDK keeps curand.h and related headers outside the CUDA folder.
os.environ["CPATH"] = os.environ.get("CUDA_MATH_INCLUDE", HPC_SDK + "/math_libs/12.6/include")
# Transformers would otherwise fetch optional GPU kernels from the Hub.
os.environ["USE_HUB_KERNELS"] = "NO"
