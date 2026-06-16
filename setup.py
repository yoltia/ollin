from setuptools import setup, find_packages

setup(
    name="ollin-py",
    version="1.0.0",
    author="Luis E. Sánchez-González",
    author_email="luis.sanchez25@uabc.edu.mx",
    description="An object-oriented framework for computational physics education",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yoltia/ollin",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Education",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21",
        "scipy>=1.7",
    ],
    extras_require={
        "visualization": ["matplotlib>=3.4", "plotly>=5.0"],
        "apps":          ["matplotlib>=3.4"],
        "dev":           ["pytest>=7.0", "pytest-cov"],
    },
)
