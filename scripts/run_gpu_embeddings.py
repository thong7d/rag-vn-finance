"""Bounded GPU execution with real-model canary, progress and hardware provenance."""
import argparse
import importlib.metadata
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunk_source import iter_verified_chunks, read_chunk_report
from rag_release.embedding import E5Encoder, embed_chunks
from rag_release.manifest import canonical_bytes, file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=10800)
    args = parser.parse_args()
    if not 60 <= args.max_seconds <= 10800:
        parser.error("GPU work must be bounded between 60 and 10800 seconds")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    evidence = {
        "schema_version": 1, "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "input_job_sha256": file_sha256(args.input / "job.json"),
        "max_seconds": args.max_seconds, "compute_dtype": "float32", "tf32": False, "seed": 0,
        "packages": {name: importlib.metadata.version(name) for name in
                     ["torch", "transformers", "numpy", "pydantic", "huggingface-hub"]},
    }
    try:
        import torch
        config = ChunkBuildConfig.model_validate_json((args.input / "config.json").read_bytes())
        report = read_chunk_report(args.input, config)
        samples = []
        # Fully exhaust validation before loading/downloads, and collect bounded canary text.
        for chunk in iter_verified_chunks(args.input, config, report):
            if len(samples) < 4:
                samples.append(config.embedding.passage_prefix + chunk.text)
        encoder = E5Encoder(config.embedding, device="cuda")
        evidence.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        warm = encoder(samples)
        solo = np.concatenate([encoder([sample]) for sample in samples])
        if (warm.shape != (len(samples), config.embedding.dimensions)
                or not np.isfinite(warm).all()
                or not np.allclose(np.linalg.norm(warm, axis=1), 1, atol=1e-5)
                or not np.allclose(warm, solo, atol=1e-4, rtol=1e-4)):
            raise ValueError("Real E5 batch/padding/normalization canary failed")
        evidence["canary"] = {"rows": len(samples), "max_batch_difference": float(np.max(np.abs(warm - solo))),
                              "status": "passed"}
        print(json.dumps({"event": "model_canary", **evidence["canary"]}), flush=True)
        encoded_rows, last_progress = 0, started
        def bounded_encode(texts):
            nonlocal encoded_rows, last_progress
            if time.monotonic() - started >= args.max_seconds:
                raise TimeoutError("GPU job deadline reached; verified batches remain resumable")
            result = encoder(texts)
            encoded_rows += len(texts)
            now = time.monotonic()
            if now - last_progress >= 30:
                print(json.dumps({"event": "embedding_progress", "new_rows": encoded_rows,
                                  "elapsed_seconds": round(now - started, 2)}), flush=True)
                last_progress = now
            return result
        result = embed_chunks(
            args.input, config=config, cache_directory=args.output / "cache",
            checkpoint_path=args.output / "checkpoint.json", output=args.output / "vectors",
            encoder=bounded_encode,
        )
        evidence.update(status="success", result=result, newly_encoded_rows=encoded_rows,
                        peak_gpu_bytes=torch.cuda.max_memory_allocated(0))
        print(json.dumps({"event": "embedding_complete", **result}), flush=True)
    except BaseException as exc:
        evidence.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        evidence["elapsed_seconds"] = round(time.monotonic() - started, 3)
        evidence["finished_at"] = datetime.now(timezone.utc).isoformat()
        with (args.output / "execution.json").open("wb") as stream:
            stream.write(canonical_bytes(evidence))
            stream.flush()
            os.fsync(stream.fileno())


if __name__ == "__main__":
    main()
