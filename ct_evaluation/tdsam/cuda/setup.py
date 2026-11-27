"""Build the SIFA CUDA extension for the locally installed PyTorch/CUDA."""
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = Path(__file__).resolve().parent / 'src'
sources = sorted(root.glob('*.cpp')) + sorted((root/'cuda').glob('*.cu'))
setup(
    name='tdsam-sifa-extension', version='0.1.0',
    ext_modules=[CUDAExtension(
        '_ext', sources=[str(p) for p in sources], include_dirs=[str(root)],
        define_macros=[('WITH_CUDA', None)],
        extra_compile_args={'cxx': [], 'nvcc': [
            '-DCUDA_HAS_FP16=1', '-D__CUDA_NO_HALF_OPERATORS__',
            '-D__CUDA_NO_HALF_CONVERSIONS__', '-D__CUDA_NO_HALF2_OPERATORS__',
        ]},
    )],
    cmdclass={'build_ext': BuildExtension},
)
