from setuptools import setup, find_packages

setup(
    name="vigil-core",
    version="2.0.0",
    description="An Explainable Edge Hallucination Verifier for 24 FPS Video Streams",
    author="VIGIL AI Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        "pyyaml>=6.0",
        "pydantic>=2.5.0",
        "fastapi>=0.109.0",
        "uvicorn>=0.27.0",
    ],
    entry_points={
        "console_scripts": [
            "vigil-server=src.api.routes:start_server",
            "vigil-eval=scripts.run_pope_eval:main",
            "vigil-ablation=scripts.run_ablation:main",
        ],
    },
)
