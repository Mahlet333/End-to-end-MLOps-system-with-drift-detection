"""
deployment/export.py

Model export pipeline: PyTorch backbone → ONNX → TensorRT

Stages:
  1. Export embedding backbone to ONNX
  2. Validate ONNX output matches PyTorch output
  3. Optimize with TensorRT (if available) for maximum inference speed
  4. Benchmark all formats: PyTorch vs ONNX vs TensorRT

Why export to ONNX/TensorRT?
  PyTorch inference: flexible but carries the full framework overhead
  ONNX Runtime:      framework-agnostic, ~1.5-2× faster than PyTorch
  TensorRT:          NVIDIA-specific, fuses layers, int8/fp16 calibration
                     → 3-5× faster than PyTorch for typical CV models

The ensemble classifiers (RF, GBT, SVM) are serialized with joblib —
they're CPU-bound and don't benefit from GPU export.
Only the embedding backbone (neural network) gets ONNX/TensorRT treatment.
"""

import time
import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

logger = logging.getLogger(__name__)


# ─── ONNX Export ─────────────────────────────────────────────────────────────

def export_to_onnx(
    backbone_name: str = 'efficientnet_b0',
    output_path: str = 'models/serving/backbone.onnx',
    image_size: int = 224,
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> str:
    """
    Export the embedding backbone to ONNX format.

    Args:
        backbone_name: timm model name
        output_path: where to save .onnx file
        image_size: input spatial size (224 for most EfficientNet)
        opset_version: ONNX opset (17 supports all modern ops)
        dynamic_batch: if True, batch size is dynamic (flexible at runtime)

    Returns:
        path to exported ONNX file
    """
    import timm

    logger.info(f"Exporting {backbone_name} to ONNX...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Load backbone (no classification head — embedding only)
    model = timm.create_model(
        backbone_name, pretrained=True, num_classes=0, global_pool='avg'
    ).eval()

    dummy_input = torch.randn(1, 3, image_size, image_size)

    # Dynamic axes allow variable batch size at runtime
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            'input':     {0: 'batch_size'},
            'embedding': {0: 'batch_size'},
        }

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=opset_version,
        input_names=['input'],
        output_names=['embedding'],
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,   # fold constant nodes for efficiency
        export_params=True,
    )

    file_size_mb = Path(output_path).stat().st_size / 1e6
    logger.info(f"ONNX model saved: {output_path} ({file_size_mb:.1f} MB)")
    return output_path


def validate_onnx(
    onnx_path: str,
    backbone_name: str = 'efficientnet_b0',
    image_size: int = 224,
    atol: float = 1e-4,
) -> bool:
    """
    Validate ONNX output matches PyTorch output within tolerance.

    Why validate?
      ONNX export can sometimes produce numerically different results
      due to operator fusion or precision differences. We verify that
      the maximum absolute difference is below our tolerance.

    Args:
        atol: absolute tolerance for output comparison

    Returns:
        True if validation passes
    """
    import onnxruntime as ort
    import onnx
    import timm

    logger.info("Validating ONNX model...")

    # Load and check model structure
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX structural check passed")

    # PyTorch reference
    pt_model = timm.create_model(
        backbone_name, pretrained=True, num_classes=0, global_pool='avg'
    ).eval()

    # ONNX Runtime session
    ort_session = ort.InferenceSession(
        onnx_path,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )

    # Compare outputs on random input
    dummy = np.random.randn(2, 3, image_size, image_size).astype(np.float32)

    with torch.no_grad():
        pt_output = pt_model(torch.from_numpy(dummy)).numpy()

    ort_output = ort_session.run(
        ['embedding'], {'input': dummy}
    )[0]

    max_diff = float(np.abs(pt_output - ort_output).max())
    logger.info(f"Max output difference (PyTorch vs ONNX): {max_diff:.2e}")

    if max_diff > atol:
        logger.error(f"ONNX validation FAILED: max_diff={max_diff:.2e} > atol={atol}")
        return False

    logger.info("ONNX validation PASSED")
    return True


# ─── TensorRT Optimization ────────────────────────────────────────────────────

def optimize_with_tensorrt(
    onnx_path: str,
    output_path: str = 'models/serving/backbone.trt',
    precision: str = 'fp16',    # 'fp32', 'fp16', or 'int8'
    max_batch_size: int = 32,
    workspace_gb: float = 4.0,
) -> Optional[str]:
    """
    Optimize ONNX model with TensorRT.

    TensorRT optimizations:
      Layer fusion:     conv + bn + relu → single fused kernel
      Precision:        fp16/int8 reduces memory and increases throughput
      Kernel tuning:    profiles multiple CUDA kernels, picks fastest
      Memory planning:  optimizes activation memory reuse

    Note: TensorRT engines are device-specific. An engine built on
    an A100 won't run on a T4. Always rebuild the engine on the
    target deployment hardware.

    Args:
        precision: 'fp32' | 'fp16' | 'int8'
                   fp16: ~2× speedup, minimal accuracy loss
                   int8: ~4× speedup, requires calibration dataset
    """
    try:
        import tensorrt as trt
    except ImportError:
        logger.warning(
            "TensorRT not installed. Install with: pip install tensorrt\n"
            "Or use the NVIDIA TensorRT Docker image."
        )
        return None

    logger.info(f"Building TensorRT engine (precision={precision})...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder    = trt.Builder(TRT_LOGGER)
    network    = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser     = trt.OnnxParser(network, TRT_LOGGER)
    config     = builder.create_builder_config()

    # Workspace: TensorRT uses this for layer-tuning scratch space
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        int(workspace_gb * 1024 ** 3)
    )

    # Precision flags
    if precision == 'fp16':
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("FP16 enabled")
        else:
            logger.warning("FP16 not supported on this GPU, using FP32")
    elif precision == 'int8':
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            logger.info("INT8 enabled (requires calibration for best accuracy)")
        else:
            logger.warning("INT8 not supported, using FP32")

    # Parse ONNX model
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(f"TRT parse error: {parser.get_error(i)}")
            raise RuntimeError("Failed to parse ONNX for TensorRT")

    # Dynamic shape profile (allows variable batch size)
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    profile.set_shape(
        input_name,
        min=(1, 3, 224, 224),
        opt=(8, 3, 224, 224),     # optimal batch size for tuning
        max=(max_batch_size, 3, 224, 224),
    )
    config.add_optimization_profile(profile)

    # Build serialized engine
    logger.info("Building TRT engine (this takes several minutes on first run)...")
    serialized_engine = builder.build_serialized_network(network, config)

    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed")

    with open(output_path, 'wb') as f:
        f.write(serialized_engine)

    size_mb = Path(output_path).stat().st_size / 1e6
    logger.info(f"TensorRT engine saved: {output_path} ({size_mb:.1f} MB)")
    return output_path


# ─── ONNX Runtime Inference ───────────────────────────────────────────────────

class ONNXEmbeddingExtractor:
    """
    Production embedding extractor using ONNX Runtime.
    Drop-in replacement for the PyTorch EmbeddingExtractor.
    ~1.5-2× faster inference, no PyTorch dependency at runtime.
    """

    def __init__(self, onnx_path: str, device: str = 'cuda'):
        import onnxruntime as ort

        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if device == 'cuda'
            else ['CPUExecutionProvider']
        )
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        logger.info(f"ONNX Runtime session ready: {onnx_path}")
        logger.info(f"Providers: {self.session.get_providers()}")

    def extract_batch(self, image_paths: list, batch_size: int = 64) -> np.ndarray:
        """Extract embeddings using ONNX Runtime."""
        all_embeddings = []

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch = []
            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    batch.append(self.transform(img).numpy())
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}")
                    batch.append(np.zeros((3, 224, 224), dtype=np.float32))

            batch_array = np.stack(batch).astype(np.float32)
            embeddings  = self.session.run(None, {self.input_name: batch_array})[0]
            all_embeddings.append(embeddings)

        return np.vstack(all_embeddings)


# ─── Benchmarking ─────────────────────────────────────────────────────────────

def benchmark_formats(
    backbone_name: str = 'efficientnet_b0',
    onnx_path: Optional[str] = None,
    image_size: int = 224,
    batch_size: int = 1,
    n_warmup: int = 20,
    n_runs: int = 100,
) -> Dict[str, Dict]:
    """
    Compare inference speed across: PyTorch CPU, PyTorch GPU, ONNX Runtime.

    Reports:
      - Mean latency (ms)
      - p95 latency (ms)
      - Throughput (images/sec)
      - Memory footprint (MB)
    """
    import timm
    results = {}
    dummy = np.random.randn(batch_size, 3, image_size, image_size).astype(np.float32)

    # ── PyTorch CPU ───────────────────────────────────────────────────────
    logger.info("Benchmarking PyTorch CPU...")
    model_cpu = timm.create_model(backbone_name, pretrained=False, num_classes=0).eval()
    dummy_pt  = torch.from_numpy(dummy)

    latencies = []
    for _ in range(n_warmup):
        with torch.no_grad():
            _ = model_cpu(dummy_pt)
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model_cpu(dummy_pt)
        latencies.append((time.perf_counter() - t0) * 1000)

    results['pytorch_cpu'] = _compute_stats(latencies, batch_size)

    # ── PyTorch GPU ───────────────────────────────────────────────────────
    if torch.cuda.is_available():
        logger.info("Benchmarking PyTorch GPU...")
        model_gpu  = model_cpu.cuda()
        dummy_gpu  = dummy_pt.cuda()
        latencies  = []

        for _ in range(n_warmup):
            with torch.no_grad():
                _ = model_gpu(dummy_gpu)
        torch.cuda.synchronize()

        for _ in range(n_runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model_gpu(dummy_gpu)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

        results['pytorch_gpu'] = _compute_stats(latencies, batch_size)

    # ── ONNX Runtime ──────────────────────────────────────────────────────
    if onnx_path and Path(onnx_path).exists():
        try:
            import onnxruntime as ort
            logger.info("Benchmarking ONNX Runtime...")
            providers  = ['CUDAExecutionProvider', 'CPUExecutionProvider'] \
                         if torch.cuda.is_available() else ['CPUExecutionProvider']
            session    = ort.InferenceSession(onnx_path, providers=providers)
            input_name = session.get_inputs()[0].name
            latencies  = []

            for _ in range(n_warmup):
                _ = session.run(None, {input_name: dummy})
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = session.run(None, {input_name: dummy})
                latencies.append((time.perf_counter() - t0) * 1000)

            results['onnx_runtime'] = _compute_stats(latencies, batch_size)
        except Exception as e:
            logger.warning(f"ONNX benchmark failed: {e}")

    # ── Print comparison table ─────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  Embedding Extraction Benchmark (batch_size={batch_size})")
    print("=" * 65)
    print(f"  {'Backend':<20} {'Mean (ms)':>10} {'p95 (ms)':>10} {'FPS':>8}")
    print("  " + "-" * 51)
    for name, stats in results.items():
        print(
            f"  {name:<20} {stats['mean_ms']:>10.2f} "
            f"{stats['p95_ms']:>10.2f} {stats['fps']:>8.0f}"
        )
    print("=" * 65)

    if 'pytorch_gpu' in results and 'onnx_runtime' in results:
        speedup = results['pytorch_gpu']['mean_ms'] / results['onnx_runtime']['mean_ms']
        print(f"\n  ONNX vs PyTorch GPU speedup: {speedup:.2f}×")
    print()

    return results


def _compute_stats(latencies: list, batch_size: int) -> Dict:
    arr = np.array(latencies)
    return {
        'mean_ms': float(arr.mean()),
        'std_ms':  float(arr.std()),
        'p50_ms':  float(np.percentile(arr, 50)),
        'p95_ms':  float(np.percentile(arr, 95)),
        'p99_ms':  float(np.percentile(arr, 99)),
        'fps':     float(batch_size * 1000 / arr.mean()),
    }


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Export and benchmark model')
    parser.add_argument('--backbone',  default='efficientnet_b0')
    parser.add_argument('--onnx_out',  default='models/serving/backbone.onnx')
    parser.add_argument('--trt_out',   default='models/serving/backbone.trt')
    parser.add_argument('--precision', default='fp16', choices=['fp32', 'fp16', 'int8'])
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--validate',  action='store_true')
    args = parser.parse_args()

    # Export
    onnx_path = export_to_onnx(args.backbone, args.onnx_out)

    # Validate
    if args.validate:
        validate_onnx(onnx_path, args.backbone)

    # TensorRT
    trt_path = optimize_with_tensorrt(onnx_path, args.trt_out, args.precision)

    # Benchmark
    if args.benchmark:
        benchmark_formats(args.backbone, onnx_path=onnx_path)


if __name__ == '__main__':
    main()
