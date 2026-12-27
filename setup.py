"""pip install --no-build-isolation .      (needs PyTorch, a matching CUDA toolkit, and a C++ compiler)
FDN_ARCH=89 pip install ...               builds for another card generation. Only 86 (RTX 3090) has been tested."""
import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
a = os.environ.get("FDN_ARCH", "86")
flags = {"cxx": ["-O3", "-std=c++17"], "nvcc": ["-O3", "-std=c++17", f"-gencode=arch=compute_{a},code=sm_{a}", "-Xptxas", "-warn-spills"]}
setup(name="fullrate", version="0.1.0", license="Apache-2.0", description="CUDA kernels that run Wan 2.2 video fast on one RTX 3090", packages=["fullrate"], package_data={"fullrate": ["csrc/*.cu"]}, python_requires=">=3.10",
      ext_modules=[CUDAExtension(f"fullrate.{n}", [f"fullrate/csrc/{n}.cu"], extra_compile_args=flags) for n in ("fdn_gemm", "fdn_ops", "fdn_vae", "fdn_conv", "fdn_attn", "fdn_small")], cmdclass={"build_ext": BuildExtension})
