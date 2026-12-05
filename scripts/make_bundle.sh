#!/usr/bin/env bash
# Build a self-contained folder to copy to an edge device (Pi / laptop / phone-Termux):
#   bash scripts/make_bundle.sh kvasir            -> bundle_kvasir.tar.gz
# On the device:  tar xzf bundle_kvasir.tar.gz && cd bundle && bash setup_device.sh && bash run_device.sh <name>
set -e
cd "$(dirname "$0")/.."
DS=${1:-kvasir}
B=deploy/bundle_$DS/bundle; rm -rf deploy/bundle_$DS; mkdir -p $B/deploy
cp -r edge $B/ ; rm -rf $B/edge/__pycache__
cp cache/${DS}_256_test.npz $B/
rsync -a --exclude '*_pre.onnx' deploy/$DS $B/deploy/
cp scripts/device/setup_device.sh scripts/device/run_device.sh $B/
tar czf deploy/bundle_$DS.tar.gz -C deploy/bundle_$DS bundle
du -sh deploy/bundle_$DS.tar.gz
