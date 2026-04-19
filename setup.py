from setuptools import setup, find_packages
setup(
    name="mlops-cifar-pipeline",
    version="1.0.0",
    description="End-to-end MLOps pipeline for CIFAR-10 image classification",
    packages=find_packages(),
    python_requires=">=3.10",
)
