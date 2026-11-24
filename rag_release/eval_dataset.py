"""Version QA scope and grouped tuning/holdout assignment, without removing source articles."""
import math
import unicodedata

from rag_release.manifest import canonical_hash


def split_qa(rows, *, document_years, indexed_doc_ids, seed, tuning_fraction):
    if (not isinstance(seed, str) or not seed.strip()
            or isinstance(tuning_fraction, bool) or not isinstance(tuning_fraction, (float, int))
            or not math.isfinite(tuning_fraction) or not 0 < tuning_fraction < 1):
        raise ValueError("A fixed seed and tuning fraction between zero and one are required")
    accepted, excluded, questions = [], [], set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"question", "ground_truth", "contexts", "doc_id"}:
            raise ValueError("QA schema must contain question, ground_truth, contexts and doc_id")
        if any(not isinstance(row[name], str) or not row[name].strip()
               for name in ["question", "ground_truth", "doc_id"]):
            raise ValueError("QA fields must be nonempty text")
        if (not isinstance(row["contexts"], list) or not row["contexts"]
                or any(not isinstance(context, str) or not context.strip() for context in row["contexts"])):
            raise ValueError("QA evidence contexts must be nonempty text")
        normalized = " ".join(unicodedata.normalize("NFC", row["question"]).casefold().split())
        if normalized in questions:
            raise ValueError("Duplicate questions can leak across evaluation groups")
        questions.add(normalized)
        identifier = row["doc_id"]
        year = document_years.get(identifier)
        if type(year) is not int:
            raise ValueError("QA source document has no verified publication year")
        record = {**row, "contexts": list(row["contexts"]), "qa_id": canonical_hash(row),
                  "publication_year": year, "qrels": {identifier: 1}}
        if not 2015 <= year <= 2024:
            excluded.append({**record, "reason": "OUTSIDE_CORPUS_WINDOW"})
            continue
        if identifier not in indexed_doc_ids:
            raise ValueError("An in-scope QA source is missing from the candidate corpus")
        accepted.append(record)
    groups = sorted({row["doc_id"] for row in accepted},
                    key=lambda identifier: canonical_hash({"seed": seed, "doc_id": identifier}))
    if len(groups) < 2:
        raise ValueError("Grouped evaluation requires at least two source documents")
    boundary = max(1, min(len(groups) - 1, math.floor(len(groups) * tuning_fraction)))
    tuning_ids = set(groups[:boundary])
    tuning = sorted((row for row in accepted if row["doc_id"] in tuning_ids), key=lambda row: row["qa_id"])
    holdout = sorted((row for row in accepted if row["doc_id"] not in tuning_ids), key=lambda row: row["qa_id"])
    return {
        "tuning": tuning, "holdout": holdout,
        "excluded": sorted(excluded, key=lambda row: row["qa_id"]),
        "canary_ids": [row["qa_id"] for row in tuning[:5]],
    }


def write_eval_split(qa_path, source_path, corpus_path, *, output, seed, tuning_fraction):
    import hashlib
    import os
    from pathlib import Path
    import tempfile

    from rag_release.corpus import _timestamp, validate_records
    from rag_release.io import load_rows, publish_directory
    from rag_release.manifest import canonical_bytes, file_sha256

    inputs = {name: Path(path) for name, path in
              [("qa", qa_path), ("source", source_path), ("corpus", corpus_path)]}
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    corpus = validate_records(load_rows(inputs["corpus"]))
    if corpus.quarantine or not corpus.documents:
        raise ValueError("Evaluation needs a complete valid candidate corpus")
    years = {}
    for row in load_rows(inputs["source"]):
        identifier = row.get("doc_id") or hashlib.sha256(row["url"].encode()).hexdigest()[:16]
        year = _timestamp(row.get("time")).year
        if row.get("year") is not None and int(row["year"]) != year:
            raise ValueError("Source year metadata mismatch")
        if identifier in years and years[identifier] != year:
            raise ValueError("Conflicting publication years for one document")
        years[identifier] = year
    result = split_qa(list(load_rows(inputs["qa"])), document_years=years,
                      indexed_doc_ids={doc.doc_id for doc in corpus.documents},
                      seed=seed, tuning_fraction=tuning_fraction)
    if any(file_sha256(path) != hashes[name] for name, path in inputs.items()):
        raise ValueError("Evaluation inputs changed during preparation")
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eval-split-", dir=output.parent) as temporary:
        staging = Path(temporary)
        canary_ids = set(result["canary_ids"])
        partitions = {name: result[name] for name in ["tuning", "holdout", "excluded"]}
        partitions["canary"] = [row for row in result["tuning"] if row["qa_id"] in canary_ids]
        for name, records in partitions.items():
            with (staging / f"{name}.jsonl").open("wb") as stream:
                for record in records:
                    stream.write(canonical_bytes(record) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
        report = {
            "schema_version": 1, "operation": "eval-split",
            "scope": {"start_year": 2015, "end_year": 2024},
            "seed": seed, "tuning_fraction": tuning_fraction,
            "accepted_qa_count": len(result["tuning"]) + len(result["holdout"]),
            "excluded_qa_count": len(result["excluded"]),
            "tuning_qa_count": len(result["tuning"]), "holdout_qa_count": len(result["holdout"]),
            "tuning_documents": len({row["doc_id"] for row in result["tuning"]}),
            "holdout_documents": len({row["doc_id"] for row in result["holdout"]}),
            "canary_ids": result["canary_ids"], "input_sha256": hashes,
            "corpus_sha256": corpus.fingerprint, "indexed_document_count": len(corpus.documents),
            "files": {path.name: file_sha256(path) for path in sorted(staging.iterdir())},
            "implementation_sha256": canonical_hash({
                name: file_sha256(Path(__file__).parent / name)
                for name in ["eval_dataset.py", "corpus.py", "io.py", "manifest.py"]
            }),
        }
        with (staging / "report.json").open("wb") as stream:
            stream.write(canonical_bytes(report))
            stream.flush()
            os.fsync(stream.fileno())
        publish_directory(staging, output)
    return report
