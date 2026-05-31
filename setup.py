from setuptools import find_packages, setup

setup(
    name="fibrillate",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0",
        "numpy>=1.24",
        "pandas>=1.5",
        "scipy>=1.10",
        "scikit-learn>=1.2",
        "einops>=0.6",
        "pyyaml>=6.0",
        "tqdm>=4.0",
        "matplotlib>=3.5",
        "wfdb>=4.0",
        "h5py>=3.0",
    ],
)
