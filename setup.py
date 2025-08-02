#!/usr/bin/env python3
"""
Setup script for CCTV - Real-Time Object Detection System
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="cctv",
    version="1.0.0",
    description="High-performance real-time CCTV system with AI-powered object detection",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/cctv_realtime",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Video :: Capture",
        "Topic :: Security",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    entry_points={
        "console_scripts": [
            "cctv=cctv:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.ttf", "*.png", "*.pt"],
    },
    keywords="cctv, surveillance, object-detection, yolo, real-time, ai, computer-vision",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/cctv_realtime/issues",
        "Source": "https://github.com/yourusername/cctv_realtime",
        "Documentation": "https://github.com/yourusername/cctv_realtime#readme",
    },
) 