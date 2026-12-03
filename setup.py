from setuptools import setup, find_packages

setup(
    name="gaussian-classification",
    version="0.1.0",
    packages=find_packages(include=["gaussian_classification", "gaussian_classification.*"]),
    install_requires=["numpy", "scipy", "fisher-rao"],
)
