# EdgeSeg-NAS: hardware-, quantization- and network-aware segmentation for edge devices

Medical image segmentation models that are searched, quantised and **measured on the devices they will run on**
(old PCs, Raspberry Pi, phones), including whether to run locally, offload, or split with a server.

Plan, research questions and roadmap: [`.github/PLAN.md`](.github/PLAN.md) · device protocol: [`.github/DEVICES.md`](.github/DEVICES.md).
The previous DARTS UNet++ + Swin/Deformable code is at tag `legacy-darts-v1`.

## Layout
| path | what |
|---|---|
| `edgeseg/data.py` | raw datasets -> `cache/<ds>_256.npz`, fixed leak-free splits in `splits/` |
| `edgeseg/models/` | UNet-32/16/8, UNeXt, EGE-UNet (vendored, licences in headers), smp U-Nets |
| `edgeseg/train.py` | shared training recipe for every model |
| `edgeseg/deploy.py` | ONNX, ORT-INT8, OpenVINO FP32/FP16/INT8 + accuracy of each |
| `edgeseg/to_tflite.py` | LiteRT FP32/INT8 (env `edgeseg-tflite`) |
| `edgeseg/split.py` | head/tail ONNX pairs for split (device/server) inference |
| `edgeseg/report.py` | `results/REPORT.md` + Pareto plots |
| `edge/` | self-contained device code (numpy + runtime): `bench`, `evaluate`, `server`, `client` |
| `scripts/` | `run_baselines`, `deploy_all`, `nnunet`, `make_bundle`, `netem`, `device/*` |
| `datasets/`, `utils/` | legacy loaders/losses kept for ACDC/CHAOS/COVID (not used by the edge pipeline) |

## Environments
`edgeseg` (torch 2.9.1 cu128, onnxruntime, openvino, nncf, timm, smp) · `edgeseg-tflite` (litert-torch) ·
`nnunet` (nnunetv2, torch 2.8 — nnU-Net excludes torch 2.9). All under `/mnt/data/Application/miniconda3/envs/`.

Quick start: see section 10 of `.github/PLAN.md`.
