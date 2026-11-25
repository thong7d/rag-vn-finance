"""The local CLI writes deterministic corpus artifacts and refuses accidental overwrite."""
import json
import subprocess
import sys

from tests.unit.test_corpus_pipeline import article


def run_cli(*arguments):
    return subprocess.run([sys.executable, "-m", "rag_release", *map(str, arguments)],
                          text=True, capture_output=True, timeout=20)


def test_embed_cli_passes_explicit_legacy_backfill_flag(tmp_path, monkeypatch, capsys):
    from rag_release.__main__ import main
    from rag_release import embedding
    from tests.unit.test_release_manifest import payload

    settings = payload()
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({name: settings[name] for name in ['chunker', 'embedding']}))
    seen = []

    def build(*args, **kwargs):
        seen.append(kwargs['backfill_rows'])
        return {'operation': 'embed'}

    monkeypatch.setattr(embedding, 'embed_chunks', build)
    arguments = ['embed', '--chunks', str(tmp_path / 'chunks'), '--config', str(config),
                 '--cache', str(tmp_path / 'cache'), '--checkpoint', str(tmp_path / 'checkpoint'),
                 '--output', str(tmp_path / 'vectors')]
    assert main(arguments) == 0
    assert main(arguments + ['--backfill-rows']) == 0
    assert seen == [False, True]
    capsys.readouterr()


def test_validate_cli_reproduces_documents_and_quarantine_without_content_logs(tmp_path):
    source = tmp_path / "source.jsonl"
    rows = [article("doc-b"), article("doc-a"), article("invalid", time="unparseable")]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    first, second = tmp_path / "first", tmp_path / "second"
    for output in [first, second]:
        result = run_cli("validate", "--input", source, "--output", output)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        assert report["document_count"] == 2 and report["quarantine_count"] == 1
        assert rows[0]["content"] not in result.stdout + result.stderr
    assert (first / "documents.jsonl").read_bytes() == (second / "documents.jsonl").read_bytes()
    assert (first / "quarantine.jsonl").read_bytes() == (second / "quarantine.jsonl").read_bytes()
    rerun = run_cli("validate", "--input", source, "--output", first)
    assert rerun.returncode == 0


def test_chunk_cli_preserves_original_metadata_and_reports_content_ids(tmp_path, monkeypatch, capsys):
    from rag_release.__main__ import main
    from rag_release import chunking
    from tests.unit.test_chunk_pipeline import WordTokenizer
    from tests.unit.test_release_manifest import payload

    source, base, output = tmp_path / "source.jsonl", tmp_path / "base", tmp_path / "chunks"
    source.write_text(json.dumps(article()) + "\n", encoding="utf-8")
    assert main(["validate", "--input", str(source), "--output", str(base)]) == 0
    capsys.readouterr()
    settings = payload()
    config = tmp_path / "chunking.json"
    config.write_text(json.dumps({"chunker": settings["chunker"], "embedding": settings["embedding"]}),
                      encoding="utf-8")
    monkeypatch.setattr(chunking, "load_tokenizer", lambda _: WordTokenizer())
    assert main(["chunk", "--input", str(base / "documents.jsonl"),
                 "--config", str(config), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    chunks = [json.loads(line) for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert report["chunk_count"] == len(chunks) > 0
    assert report["documents_indexed"] == 1
    assert all(row["doc_id"] == article()["doc_id"] and row["url"] == article()["url"] for row in chunks)
    assert len({row["chunk_id"] for row in chunks}) == len(chunks)


def test_validate_cli_refuses_overwriting_a_different_input_and_keeps_previous_files(tmp_path):
    source, output = tmp_path / "source.jsonl", tmp_path / "output"
    source.write_text(json.dumps(article("doc-a")) + "\n", encoding="utf-8")
    assert run_cli("validate", "--input", source, "--output", output).returncode == 0
    original = (output / "documents.jsonl").read_bytes()
    source.write_text(json.dumps(article("different")) + "\n", encoding="utf-8")
    assert run_cli("validate", "--input", source, "--output", output).returncode != 0
    assert (output / "documents.jsonl").read_bytes() == original


def test_delta_cli_binds_the_exact_base_fingerprint_and_changes_three_document_states(tmp_path):
    source, base, target = tmp_path / "source.jsonl", tmp_path / "base", tmp_path / "target"
    source.write_text("\n".join(json.dumps(article(identifier)) for identifier in ["doc-a", "doc-b"]) + "\n",
                      encoding="utf-8")
    built = run_cli("validate", "--input", source, "--output", base)
    assert built.returncode == 0, built.stderr
    base_hash = json.loads(built.stdout)["corpus_sha256"]
    batch = tmp_path / "delta.json"
    batch.write_text(json.dumps({"base_sha256": base_hash, "operations": [
        {"op": "add", "doc_id": "doc-c", "document": article("doc-c")},
        {"op": "update", "doc_id": "doc-a", "document": article("doc-a", title="Corrected historical title")},
        {"op": "delete", "doc_id": "doc-b"},
    ]}), encoding="utf-8")
    changed = run_cli("delta", "--base", base / "documents.jsonl", "--batch", batch, "--output", target)
    assert changed.returncode == 0, changed.stderr
    result = [json.loads(line) for line in (target / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["doc_id"] for row in result] == ["doc-a", "doc-c"]
    assert result[0]["title"] == "Corrected historical title"
    assert json.loads(changed.stdout)["corpus_sha256"] != base_hash
