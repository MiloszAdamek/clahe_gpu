#!/usr/bin/env bash
# Setup OpenCL na Google Colab (runtime GPU)
mkdir -p /etc/OpenCL/vendors
echo "libnvidia-opencl.so.1" > /etc/OpenCL/vendors/nvidia.icd
pip install -q -r requirements.txt
python3 src/run_opencl.py --list-devices
