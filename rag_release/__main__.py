"""Reproducible local release pipeline commands."""
import argparse
import json
import sys
from pathlib import Path

from rag_release.corpus import ValidatedCorpus, apply_delta, corpus_fingerprint, validate_records
from rag_release.io import load_rows, write_corpus
from rag_release.manifest import canonical_hash, file_sha256


def _implementation_hash():
    root = Path(__file__).parent
    return canonical_hash({name: file_sha256(root / name)
                           for name in ["__main__.py", "corpus.py", "io.py", "manifest.py", "chunking.py", "chunk_config.py"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Versioned financial news corpus and index pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate the 2015-2024 corpus and quarantine invalid rows")
    validate.add_argument("--input", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    delta = commands.add_parser("delta", help="Apply a version-checked add/update/delete batch")
    delta.add_argument("--base", type=Path, required=True)
    delta.add_argument("--batch", type=Path, required=True)
    delta.add_argument("--output", type=Path, required=True)
    chunk = commands.add_parser("chunk", help="Build token-bounded chunks with immutable content IDs")
    chunk.add_argument("--input", type=Path, required=True)
    chunk.add_argument("--config", type=Path, required=True)
    chunk.add_argument("--output", type=Path, required=True)
    sparse = commands.add_parser("build-sparse", help="Build verified SQLite metadata and BM25")
    sparse.add_argument("--chunks", type=Path, required=True)
    sparse.add_argument("--config", type=Path, required=True)
    sparse.add_argument("--output", type=Path, required=True)
    embed = commands.add_parser("embed", help="Encode pinned chunks with checkpoint/cache resume")
    embed.add_argument("--chunks", type=Path, required=True)
    embed.add_argument("--config", type=Path, required=True)
    embed.add_argument("--cache", type=Path, required=True)
    embed.add_argument("--checkpoint", type=Path, required=True)
    embed.add_argument("--output", type=Path, required=True)
    embed.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    embed.add_argument("--backfill-rows", action="store_true",
                       help="One-time verified base replay to seed row reuse from legacy batch cache")
    split = commands.add_parser("eval-split", help="Version QA scope, doc-group holdout and a fixed tuning canary")
    split.add_argument("--qa", type=Path, required=True)
    split.add_argument("--source", type=Path, required=True)
    split.add_argument("--corpus", type=Path, required=True)
    split.add_argument("--seed", default="finance-news-eval-v1")
    split.add_argument("--tuning-fraction", type=float, default=.7)
    split.add_argument("--output", type=Path, required=True)
    dense = commands.add_parser("build-dense", help="Build and verify an isolated immutable Qdrant candidate")
    dense.add_argument("--chunks", type=Path, required=True)
    dense.add_argument("--vectors", type=Path, required=True)
    dense.add_argument("--config", type=Path, required=True)
    dense.add_argument("--qdrant-url", required=True)
    dense.add_argument("--output", type=Path, required=True)
    publish = commands.add_parser("publish-sparse", help="Publish verified SQLite to a private pinned Hub commit")
    publish.add_argument("--input", type=Path, required=True)
    publish.add_argument("--repo-id", required=True)
    publish.add_argument("--output", type=Path, required=True)
    publish.add_argument("--cache-dir", type=Path, default=Path(".artifacts/hub-cache"))
    package = commands.add_parser("package", help="Package verified artifacts into an immutable serving manifest")
    for name in ("chunks", "vectors", "sparse", "dense", "publication", "config", "serving-config", "lock-file", "output"):
        package.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "package":
            from rag_release.chunk_config import ChunkBuildConfig
            from rag_release.package import ServingConfig, package_release
            config = ChunkBuildConfig.model_validate_json(args.config.read_bytes())
            serving = ServingConfig.model_validate_json(args.serving_config.read_bytes())
            release = package_release(
                args.chunks, args.vectors, args.sparse, args.dense, args.publication,
                config=config, serving=serving, lock_file=args.lock_file, output=args.output,
            )
            print(release.model_dump_json())
            return 0
        if args.command == "publish-sparse":
            import os
            from functools import partial
            from huggingface_hub import HfApi, hf_hub_download
            from huggingface_hub.errors import HfHubHTTPError
            from rag_release.publication import publish_sparse
            token = os.environ.get("HF_TOKEN")
            if not token:
                raise ValueError("Set HF_TOKEN for private candidate publication")
            try:
                report = publish_sparse(
                    args.input, repo_id=args.repo_id, output=args.output, api=HfApi(token=token),
                    download_file=partial(hf_hub_download, token=token, cache_dir=args.cache_dir),
                )
            except HfHubHTTPError as exc:
                raise ValueError("Hub operation failed: " + type(exc).__name__) from None
            print(json.dumps(report, ensure_ascii=True))
            return 0
        if args.command == "build-dense":
            import os
            from urllib.parse import urlsplit
            from qdrant_client import QdrantClient
            from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
            from rag_release.chunk_config import ChunkBuildConfig
            from rag_release.dense import build_dense
            target = urlsplit(args.qdrant_url)
            if (target.scheme not in {"http", "https"} or not target.hostname
                    or target.username or target.password or target.query or target.fragment):
                raise ValueError("Use an HTTP(S) Qdrant endpoint without embedded credentials")
            key = os.environ.get("QDRANT_BUILD_API_KEY")
            if key and target.scheme != "https" and target.hostname not in {"localhost", "127.0.0.1"}:
                raise ValueError("Remote Qdrant credentials require HTTPS")
            settings = ChunkBuildConfig.model_validate_json(args.config.read_bytes())
            client = QdrantClient(url=args.qdrant_url, api_key=key or None, timeout=30,
                                  check_compatibility=False)
            try:
                report = build_dense(client, args.chunks, args.vectors, config=settings, output=args.output)
            except (ResponseHandlingException, UnexpectedResponse) as exc:
                raise ValueError("Qdrant operation failed: " + type(exc).__name__) from None
            finally:
                client.close()
            print(json.dumps(report, ensure_ascii=True))
            return 0
        if args.command == "eval-split":
            from rag_release.eval_dataset import write_eval_split
            report = write_eval_split(
                args.qa, args.source, args.corpus, output=args.output,
                seed=args.seed, tuning_fraction=args.tuning_fraction,
            )
            print(json.dumps(report, ensure_ascii=True))
            return 0
        if args.command == "validate":
            source_hash = file_sha256(args.input)
            batch = validate_records(load_rows(args.input))
            if file_sha256(args.input) != source_hash:
                raise ValueError("Input changed during validation")
            provenance = {"operation": "validate", "input_sha256": source_hash}
        elif args.command == "delta":
            source_hash = file_sha256(args.base)
            validated = validate_records(load_rows(args.base))
            if validated.quarantine or file_sha256(args.base) != source_hash:
                raise ValueError("Delta base must be a complete verified corpus")
            payload = json.loads(args.batch.read_bytes())
            if not isinstance(payload, dict) or set(payload) != {"base_sha256", "operations"}:
                raise ValueError("Delta batch needs base_sha256 and operations")
            if not isinstance(payload["operations"], list):
                raise ValueError("Delta operations must be a list")
            documents = apply_delta(
                validated.documents, payload["operations"],
                expected_base_sha256=payload["base_sha256"],
            )
            batch = ValidatedCorpus(documents, (), corpus_fingerprint(documents))
            provenance = {"operation": "delta", "base_sha256": validated.fingerprint,
                          "input_sha256": file_sha256(args.batch)}
        elif args.command == "embed":
            from rag_release.chunk_config import ChunkBuildConfig
            from rag_release.embedding import embed_chunks
            settings = ChunkBuildConfig.model_validate_json(args.config.read_bytes())
            report = embed_chunks(
                args.chunks, config=settings, cache_directory=args.cache,
                checkpoint_path=args.checkpoint, output=args.output, device=args.device,
                backfill_rows=args.backfill_rows,
            )
            print(json.dumps(report, ensure_ascii=True))
            return 0
        elif args.command == "build-sparse":
            from rag_release.chunk_config import ChunkBuildConfig
            from rag_release.sparse import build_sparse
            settings = ChunkBuildConfig.model_validate_json(args.config.read_bytes())
            report = build_sparse(args.chunks, config=settings, output=args.output)
            print(json.dumps(report, ensure_ascii=True))
            return 0
        else:
            from rag_release.chunk_config import ChunkBuildConfig
            from rag_release import chunking
            from rag_release.io import write_chunks
            settings = ChunkBuildConfig.model_validate_json(args.config.read_bytes())
            source_hash = file_sha256(args.input)
            validated = validate_records(load_rows(args.input))
            if validated.quarantine or file_sha256(args.input) != source_hash:
                raise ValueError("Chunk input must be a complete verified corpus")
            tokenizer = chunking.load_tokenizer(settings.chunker)
            chunks = chunking.chunk_documents(
                validated.documents, spec=settings.chunker, embedding=settings.embedding, tokenizer=tokenizer,
            )
            report = write_chunks(chunks, args.output, {
                "operation": "chunk", "corpus_sha256": validated.fingerprint,
                "config_sha256": canonical_hash(settings.model_dump(mode="json")),
                "implementation_sha256": _implementation_hash(),
            })
            print(json.dumps(report, ensure_ascii=True))
            return 0
        provenance["implementation_sha256"] = _implementation_hash()
        report = write_corpus(batch, args.output, provenance)
        print(json.dumps(report, ensure_ascii=True))
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__,
                          "message": str(exc)}, ensure_ascii=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
