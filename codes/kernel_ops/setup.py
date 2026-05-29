from setuptools import setup
import os
import glob
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension

# header direction
include_dirs = os.path.dirname(os.path.abspath(__file__))
# source code direction
source_file = glob.glob(os.path.join('*.cc'))

setup(
    name='kernel_op',
    ext_modules=[CUDAExtension('Kernel_op', sources=['kernel.cc', 'kernelKernel.cu'], include_dirs=[include_dirs])],
    cmdclass={'build_ext': BuildExtension})
