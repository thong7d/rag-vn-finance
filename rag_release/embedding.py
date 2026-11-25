"""Encode pinned E5 chunks with verified resumable batches and atomic matrix output."""
import os
import tempfile
from pathlib import Path

import numpy as np

from rag_release.cache import EmbeddingCache
from rag_release.checkpoint import encode_cached
from rag_release.chunk_source import iter_verified_chunks, read_chunk_report
from rag_release.io import publish_directory
from rag_release.manifest import canonical_bytes, canonical_hash, file_sha256


class E5Encoder:
    """Official E5 masked mean pooling; prefixes are supplied by the shared cache runner."""
    def __init__(self, spec, *, device: str):
        if spec.model != "intfloat/multilingual-e5-large" or device not in {"cuda", "cpu"}:
            raise ValueError("This encoder supports multilingual-e5-large on cpu/cuda")
        import torch
        from transformers import AutoModel, AutoTokenizer
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but no GPU is available")
        self.torch, self.spec, self.device = torch, spec, device
        torch.manual_seed(0)
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.model, revision=spec.revision, token=False, trust_remote_code=False,
        )
        self.model = AutoModel.from_pretrained(
            spec.model, revision=spec.revision, token=False, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32,
        ).to(device).eval()
        if self.model.config.hidden_size != spec.dimensions:
            raise ValueError("Pinned model dimensions differ from the release")

    def __call__(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        batch = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if batch["input_ids"].shape[1] > self.spec.max_length:
            raise ValueError("Encoder input exceeds the declared token budget")
        batch = {name: value.to(self.device) for name, value in batch.items()}
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            hidden = hidden.masked_fill(~batch["attention_mask"][..., None].bool(), 0.0)
            pooled = hidden.sum(dim=1) / batch["attention_mask"].sum(dim=1)[..., None]
            values = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return values.cpu().float().numpy()


def embed_chunks(
    chunks_directory, *, config, cache_directory: Path, checkpoint_path: Path,
    output: Path, encoder=None, device: str = "cuda",
    backfill_rows: bool = False,
) -> dict:
    source = read_chunk_report(chunks_directory, config)
    # Complete input validation precedes any billable/download/accelerator operation.
    identifiers, texts, fingerprint = [], [], None
    for chunk in iter_verified_chunks(chunks_directory, config, source):
        identifiers.append(chunk.chunk_id)
        texts.append(chunk.text)
        fingerprint = chunk.chunker_fingerprint
    cache = EmbeddingCache(cache_directory, config.embedding, fingerprint)
    active_encoder = encoder
    def encode(batch):
        nonlocal active_encoder
        if active_encoder is None:
            active_encoder = E5Encoder(config.embedding, device=device)
        return active_encoder(batch)
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vectors-", dir=output.parent) as temporary:
        staging = Path(temporary)
        vector_path = staging / "vectors.npy"
        matrix = np.lib.format.open_memmap(
            vector_path, mode="w+", dtype=np.float32,
            shape=(source.chunk_count, config.embedding.dimensions),
        )
        completed = 0
        try:
            for batch in encode_cached(texts, encoder=encode, cache=cache, checkpoint_path=checkpoint_path,
                                       backfill_rows=backfill_rows):
                matrix[completed:completed + len(batch)] = batch
                completed += len(batch)
            if completed != source.chunk_count:
                raise ValueError("Embedding output is incomplete")
        finally:
            matrix.flush()
            del matrix
        with vector_path.open("r+b") as stream:
            os.fsync(stream.fileno())
        with (staging / "chunk_ids.jsonl").open("wb") as stream:
            for identifier in identifiers:
                stream.write(canonical_bytes(identifier) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        report = {
            "schema_version": 1, "operation": "embed", "chunk_count": source.chunk_count,
            "dimensions": config.embedding.dimensions, "dtype": "float32",
            "corpus_sha256": source.corpus_sha256, "chunks_sha256": source.chunks_sha256,
            "chunk_ids_sha256": source.chunk_ids_sha256, "ordered_ids_sha256": canonical_hash(identifiers),
            "ids_file_sha256": file_sha256(staging / "chunk_ids.jsonl"),
            "config_sha256": source.config_sha256, "encoder_fingerprint": cache.identity,
            "vectors_sha256": file_sha256(vector_path),
            "implementation_sha256": canonical_hash({
                name: file_sha256(Path(__file__).parent / name)
                for name in ["embedding.py", "cache.py", "checkpoint.py", "chunk_source.py", "manifest.py"]
            }),
        }
        with (staging / "report.json").open("wb") as stream:
            stream.write(canonical_bytes(report))
            stream.flush()
            os.fsync(stream.fileno())
        publish_directory(staging, output)
    return report
