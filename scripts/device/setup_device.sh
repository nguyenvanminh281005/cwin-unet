#!/usr/bin/env bash
# One-time setup on an edge device. Works on Raspberry Pi OS (64-bit), Ubuntu/Debian laptops,
# and Android Termux (pkg install python python-numpy python-pillow first; see .github/DEVICES.md).
set -e
python3 -m venv --system-site-packages .venv 2>/dev/null || true
. .venv/bin/activate 2>/dev/null || true
pip install --upgrade pip
pip install numpy pillow onnxruntime || echo "!! onnxruntime wheel not available here"
pip install ai-edge-litert || echo "!! ai-edge-litert (TFLite) wheel not available here"
case "$(uname -m)" in x86_64) pip install openvino || true ;; esac   # Intel/AMD laptops & PCs
python3 -c "import onnxruntime as o; print('onnxruntime', o.__version__)" || true
python3 -c "import ai_edge_litert; print('litert ok')" || true
