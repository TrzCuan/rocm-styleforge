from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="rocm-styleforge",
    version="0.2.0",
    author="Indie Developer",
    author_email="dev@styleforge.ai",
    description="Real-time neural style transfer for AMD Instinct MI300X",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/DeaOnly/rocm-styleforge",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "styleforge=scripts.run_demo:main",
        ],
    },
)
