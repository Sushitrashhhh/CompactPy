from setuptools import setup, find_packages

setup(
    name="compactpy",
    packages=find_packages(include=["compactpy", "compactpy.*"]),
    description="Intelligent Context Compression Framework",
    author="Priyankar Majumdar",
    python_requires=">=3.12",
)