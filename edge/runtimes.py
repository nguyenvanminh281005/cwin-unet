"""Uniform loader for edge runtimes. Only numpy + the chosen runtime are required.

    run = load('model.onnx', threads=4)      # ONNX Runtime (CPU)
    run = load('model.xml', threads=4)       # OpenVINO IR (Intel CPU / iGPU / NPU via --ov-device)
    run = load('model.tflite', threads=4)    # LiteRT / TFLite (Raspberry Pi, Android via Termux)
    logits = run(x)                          # x: float32 NCHW in [0,1]; returns float32 N1HW logits
"""
import os

import numpy as np


def _ort(path, threads, provider=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [provider] if provider else ['CPUExecutionProvider']
    s = ort.InferenceSession(path, so, providers=providers)
    name = s.get_inputs()[0].name
    return lambda x: s.run(None, {name: x})[0], f'onnxruntime-{ort.__version__}'


def _ov(path, threads, device='CPU'):
    import openvino as ov
    core = ov.Core()
    cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    if threads and device == 'CPU':
        cfg['INFERENCE_NUM_THREADS'] = threads
    cm = core.compile_model(path, device, cfg)
    req = cm.create_infer_request()
    out = cm.output(0)

    def run(x):
        req.infer({0: x})
        return req.get_tensor(out).data.copy()
    return run, f'openvino-{ov.__version__}-{device}'


def _tflite(path, threads):
    try:
        from ai_edge_litert.interpreter import Interpreter
        rt = 'litert'
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
            rt = 'tflite_runtime'
        except ImportError:
            from tensorflow.lite import Interpreter
            rt = 'tensorflow.lite'
    it = Interpreter(model_path=path, num_threads=threads or None)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    nhwc = i['shape'][-1] == 3
    iq, oq = i['quantization'], o['quantization']

    def run(x):
        if nhwc:
            x = x.transpose(0, 2, 3, 1)
        if i['dtype'] != np.float32:  # fully-integer model
            x = np.round(x / iq[0] + iq[1]).astype(i['dtype'])
        it.set_tensor(i['index'], np.ascontiguousarray(x))
        it.invoke()
        y = it.get_tensor(o['index'])
        if o['dtype'] != np.float32:
            y = (y.astype(np.float32) - oq[1]) * oq[0]
        return y.transpose(0, 3, 1, 2) if y.ndim == 4 and y.shape[-1] == 1 and y.shape[1] != 1 else y
    return run, rt


def load(path, threads=0, ov_device='CPU', ort_provider=None):
    ext = os.path.splitext(path)[1]
    if ext == '.onnx':
        return _ort(path, threads, ort_provider)
    if ext == '.xml':
        return _ov(path, threads, ov_device)
    if ext == '.tflite':
        return _tflite(path, threads)
    raise ValueError(f'unsupported model format: {path}')


def preprocess(img_u8_hwc):
    """uint8 HWC (or NHWC) -> float32 NCHW in [0,1]. Normalisation is inside the model."""
    x = img_u8_hwc[None] if img_u8_hwc.ndim == 3 else img_u8_hwc
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def postprocess(logits):
    """logits N1HW -> uint8 mask NHW (0/1)."""
    return (logits[:, 0] > 0).astype(np.uint8)
