from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

from config import RESULTS_DIR, MODEL_ZOO

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def benchmark_inference(
    model_names: list[str] | None = None,
    num_runs: int = 50,
    seq_lengths: list[int] | None = None,
) -> list[dict[str, Any]]:
    if model_names is None:
        model_names = list(MODEL_ZOO.keys())
    if seq_lengths is None:
        seq_lengths = [128, 256, 384]

    results = []

    for model_name in model_names:
        print(f"\nBenchmarking: {model_name}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            model = AutoModelForQuestionAnswering.from_pretrained(model_name)
            model.to(device)
            model.eval()
        except Exception as e:
            print(f"  Failed to load {model_name}: {e}")
            continue

        for seq_len in seq_lengths:
            dummy_input = tokenizer(
                "What is the capital of France?" * 10,
                "Paris is the capital of France." * 20,
                max_length=seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(device)

            # warmup
            for _ in range(5):
                with torch.no_grad():
                    model(**dummy_input)

            times = []
            for _ in range(num_runs):
                start = time.perf_counter()
                with torch.no_grad():
                    model(**dummy_input)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)

            avg_time = float(np.mean(times))
            std_time = float(np.std(times))
            throughput = 1.0 / avg_time if avg_time > 0 else 0

            print(f"  seq_len={seq_len:3d} | avg={avg_time*1000:.2f}ms | ±{std_time*1000:.2f}ms | {throughput:.1f} infer/s")

            results.append({
                "model": model_name,
                "seq_length": seq_len,
                "avg_time_ms": round(avg_time * 1000, 2),
                "std_time_ms": round(std_time * 1000, 2),
                "throughput_per_sec": round(throughput, 2),
                "device": device.type,
            })

        import gc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "inference_benchmark.csv", index=False)
    print(f"\nBenchmark results saved to results/inference_benchmark.csv")

    # Try ONNX export for the first model
    try:
        _benchmark_onnx(model_names[0], seq_lengths, num_runs)
    except Exception as e:
        print(f"ONNX benchmark skipped: {e}")

    try:
        _benchmark_quantized(model_names[0], seq_lengths, num_runs)
    except Exception as e:
        print(f"Quantized benchmark skipped: {e}")

    return results


def _benchmark_onnx(model_name: str, seq_lengths: list[int], num_runs: int) -> None:
    print(f"\nONNX Benchmark for {model_name}...")
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.eval()

    import io
    dummy = tokenizer("test", "test context", return_tensors="pt")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            io.BytesIO(),
            input_names=["input_ids", "attention_mask"],
            output_names=["start_logits", "end_logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
            },
            opset_version=14,
        )
    print("  ONNX export successful")

    import onnxruntime as ort
    sess = ort.InferenceSession(
        io.BytesIO(),
        providers=["CUDAExecutionProvider" if torch.cuda.is_available() else "CPUExecutionProvider"],
    )
    results = []
    for seq_len in seq_lengths:
        dummy_input = tokenizer(
            "What is the capital?" * 10,
            "Paris is the capital." * 20,
            max_length=seq_len, padding="max_length", truncation=True, return_tensors="pt",
        )
        for _ in range(5):
            sess.run(None, {"input_ids": dummy_input["input_ids"].numpy(), "attention_mask": dummy_input["attention_mask"].numpy()})
        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            sess.run(None, {"input_ids": dummy_input["input_ids"].numpy(), "attention_mask": dummy_input["attention_mask"].numpy()})
            times.append(time.perf_counter() - start)
        avg = float(np.mean(times))
        results.append({
            "model": f"{model_name}_onnx",
            "seq_length": seq_len,
            "avg_time_ms": round(avg * 1000, 2),
            "throughput_per_sec": round(1.0 / avg, 2),
            "device": "onnx",
        })
    pd.DataFrame(results).to_csv(RESULTS_DIR / "inference_benchmark_onnx.csv", index=False)
    print("  ONNX results saved")


def _benchmark_quantized(model_name: str, seq_lengths: list[int], num_runs: int) -> None:
    print(f"\nQuantized Benchmark for {model_name}...")
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.eval()

    q_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )

    results = []
    for seq_len in seq_lengths:
        dummy_input = tokenizer(
            "What is the capital?" * 10,
            "Paris is the capital." * 20,
            max_length=seq_len, padding="max_length", truncation=True, return_tensors="pt",
        )
        with torch.no_grad():
            for _ in range(5):
                q_model(**dummy_input)
            times = []
            for _ in range(num_runs):
                start = time.perf_counter()
                q_model(**dummy_input)
                times.append(time.perf_counter() - start)
        avg = float(np.mean(times))
        results.append({
            "model": f"{model_name}_quantized",
            "seq_length": seq_len,
            "avg_time_ms": round(avg * 1000, 2),
            "throughput_per_sec": round(1.0 / avg, 2),
            "device": "cpu_quantized",
        })
        print(f"  seq_len={seq_len:3d} | quantized avg={avg*1000:.2f}ms")

    pd.DataFrame(results).to_csv(RESULTS_DIR / "inference_benchmark_quantized.csv", index=False)
