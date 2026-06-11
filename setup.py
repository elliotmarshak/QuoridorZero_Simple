"""Build the C++ Quoridor engine + MCTS extension in place.

Usage:
    python setup.py build_ext --inplace
"""

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "quoridor_cpp",
        ["quoridor.cpp", "mcts_engine.cpp"],
        cxx_std=17,
        extra_compile_args=[
            "-O3",
            "-march=native",
            "-ffast-math",
            "-funroll-loops",
        ],
    ),
]

setup(
    name="quoridor_cpp",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
