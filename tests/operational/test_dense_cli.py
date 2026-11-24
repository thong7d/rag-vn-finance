"""Run with QDRANT_TEST_URL pointing to isolated loopback Qdrant."""
import json
import os

from tests.integration.test_dense_artifact import candidate as candidate
from tests.integration.test_pipeline_cli import run_cli


def test_dense_cli_uploads_and_reports_a_real_isolated_collection(candidate):
    client, chunks, vectors, config, root = candidate
    url = os.environ.get("QDRANT_TEST_URL")
    assert url, "Set QDRANT_TEST_URL to isolated loopback Qdrant"
    config_path = root / "config.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    output = root / "dense-cli"
    result = run_cli("build-dense", "--chunks", chunks, "--vectors", vectors,
                     "--config", config_path, "--qdrant-url", url, "--output", output)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    client._test_owned_candidates = {report["collection"]}
    assert report == json.loads((output / "report.json").read_bytes())
    state = client.get_collection(report["collection"])
    assert state.points_count == report["point_count"]
    assert state.config.metadata["state"] == "complete"
