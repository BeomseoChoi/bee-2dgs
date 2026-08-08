from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


PYTHON_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PYTHON_DIR.parent
SOURCE_DIR = PROJECT_DIR / "src"

sources = [
    PYTHON_DIR / "binding.cpp",
    *sorted(SOURCE_DIR.rglob("*.cu")),
]

include_dirs = [
    PROJECT_DIR / "include",
    PROJECT_DIR / "lib",
    PROJECT_DIR / "src",
]

# Fail early instead of receiving obscure compiler errors.
for source in sources:
    if not source.is_file():
        raise FileNotFoundError(f"Source file not found: {source}")

for include_dir in include_dirs:
    if not include_dir.is_dir():
        raise FileNotFoundError(f"Include directory not found: {include_dir}")

setup(
    name="bee_rasterizer_cuda",
    ext_modules=[
        CUDAExtension(
            name="bee_rasterizer_cuda",
            sources=[str(path) for path in sources],
            include_dirs=[str(path) for path in include_dirs],
            extra_compile_args={
                "cxx": [
                    "-O3",
                    "-std=c++20",
                ],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                ],
            },
        ),
    ],
    cmdclass={
        "build_ext": BuildExtension,
    },
)