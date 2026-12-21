from setuptools import setup, find_packages

setup(
    # Package metadata
    name="fl-ids",
    version="0.1.0",
    description=(
        "Byzantine-robust Federated Learning Intrusion Detection System for IoT gateways: "
        "server-side scoring of client updates, EMA reputation and capped-simplex weighting."
    ),
    author="Raunaq Mittal",
    python_requires=">=3.10",

    # The code imports everything as `src.<package>`
    packages=find_packages(include=["src", "src.*"]),

    # Runtime dependencies — mirrors requirements.txt (without dev/test extras)
    install_requires=[
        "flwr[simulation]>=1.8.0",
        "torch>=2.2.0",
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "pandas>=2.2.0",
        "pyarrow>=15.0.0",
        "scikit-learn>=1.4.0",
        "kagglehub>=0.3.0",
        "pyyaml>=6.0.1",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
    ],

    # Optional extras for development
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "pytest-cov>=5.0.0",
            "jupyter>=1.0.0",
            "ipykernel>=6.29.0",
        ]
    },
)
