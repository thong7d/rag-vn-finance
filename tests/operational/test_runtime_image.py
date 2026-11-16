"""Accept an already-built runtime image: RUNTIME_IMAGE=finance-news-runtime:test.

These checks never build or pull an image, mount host files, or forward host
credentials. Every started container has a unique test-owned name.
"""
import json
import os
import subprocess
import uuid

import pytest


RUNTIME_PROBE = r'''
import contextlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform

modules = (
    "main", "core", "services", "routers.ask", "services.retrieval",
    "rag_release", "rag_release.ranking", "rag_release.retrieval",
    "rag_release.build_identity", "services.encoder_http", "services.release_startup",
    "services.release_deployment", "services.release_runtime",
)
missing_imports = []
for module in modules:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            importlib.import_module(module)
    except Exception:
        missing_imports.append(module)

forbidden_paths = (
    "/app/backend/.env", "/app/.env", "/app/.git", "/app/.local",
    "/app/backend/.git", "/app/backend/.local", "/app/.aws", "/app/.ssh",
)
forbidden_source_artifacts = 0
for directory, subdirectories, files in os.walk("/app", followlinks=False):
    # Installed dependencies are inspected separately; this walk checks application source.
    subdirectories[:] = [name for name in subdirectories
                          if name not in {".venv", "venv", "__pycache__"}]
    for name in subdirectories + files:
        lowered = name.lower()
        if (lowered == ".env" or lowered.startswith(".env.")
                or lowered in {".git", ".local", ".aws", ".ssh", "id_rsa", "id_ed25519"}
                or any(word in lowered for word in (
                    "credential", "recovery", "client_secret", "service_account", "service-account",
                ))
                or lowered.endswith((".pem", ".key", ".p12", ".pfx"))):
            forbidden_source_artifacts += 1

print(json.dumps({
    "python": platform.python_version(),
    "uid": os.geteuid(),
    "missing_imports": missing_imports,
    "forbidden_dependencies": [name for name in ("torch", "transformers", "pytest")
                               if importlib.util.find_spec(name) is not None],
    "forbidden_paths_present": sum(Path(path).exists() for path in forbidden_paths),
    "forbidden_source_artifacts": forbidden_source_artifacts,
    "global_site_packages": [p.name for p in Path("/usr/local/lib/python3.11/site-packages").glob("*")],
    "ensurepip_present": Path("/usr/local/lib/python3.11/ensurepip").exists(),
    "privileged_executables": sum(
        bool(p.stat().st_mode & 0o6000)
        for root in ("/usr/bin", "/usr/sbin", "/usr/local/bin")
        for p in Path(root).iterdir() if p.is_file()
    ),
}))
'''


HEALTH_PROBE = r'''
import json
import time
import urllib.error
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def status(path):
    try:
        with opener.open("http://127.0.0.1:8000" + path, timeout=1) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except (OSError, urllib.error.URLError, TimeoutError):
        return None

expires = time.monotonic() + 20
while True:
    live = status("/livez")
    if live == 200 or time.monotonic() >= expires:
        break
    time.sleep(0.1)
print(json.dumps({"livez": live, "readyz": status("/readyz")}))
'''


def docker(*arguments, timeout=30):
    """Capture daemon/application output without disclosing it in failure messages."""
    try:
        return subprocess.run(
            ["docker", *arguments], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
        )
    except FileNotFoundError:
        pytest.fail("Docker CLI is required for runtime image acceptance.", pytrace=False)
    except subprocess.TimeoutExpired:
        pytest.fail("Docker did not finish the bounded runtime image check.", pytrace=False)


def report_from(result):
    if result.returncode != 0:
        pytest.fail("The isolated runtime probe did not complete successfully.", pytrace=False)
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        pytest.fail("The runtime probe did not return its safe JSON report.", pytrace=False)
    assert isinstance(report, dict)
    return report


@pytest.fixture(scope="module")
def runtime_image():
    image = os.environ.get("RUNTIME_IMAGE", "").strip()
    if not image:
        pytest.fail("Set RUNTIME_IMAGE to the already-built local runtime image.", pytrace=False)
    daemon = docker("version", "--format", "{{.Server.Version}}")
    if daemon.returncode != 0:
        pytest.fail("A running Docker daemon is required for runtime image acceptance.", pytrace=False)
    inspected = docker("image", "inspect", image, "--format", "{{.Id}}")
    if inspected.returncode != 0:
        pytest.fail(
            "RUNTIME_IMAGE does not exist locally: the runtime image deliverable has not been built. "
            "Acceptance never builds or pulls an image.",
            pytrace=False,
        )
    return inspected.stdout.strip()


@pytest.fixture(scope="module")
def runtime_container(runtime_image):
    name = "finance-runtime-acceptance-" + uuid.uuid4().hex
    try:
        started = docker(
            "run", "--detach", "--pull=never", "--network=none", "--name", name, runtime_image,
        )
        if started.returncode != 0:
            pytest.fail("The test-owned runtime container did not start.", pytrace=False)
        yield name
    finally:
        # Inspect/remove only this UUID-owned container, including a partial start.
        present = docker("container", "inspect", name, "--format", "{{.Id}}")
        if present.returncode == 0:
            removed = docker("container", "rm", "--force", name, timeout=15)
            if removed.returncode != 0:
                pytest.fail("The test-owned runtime container could not be removed.", pytrace=False)


def test_runtime_image_has_shared_imports_pinned_python_and_only_runtime_dependencies(runtime_container):
    report = report_from(docker("exec", runtime_container, "python", "-c", RUNTIME_PROBE))

    assert report["python"] == "3.11.18"
    assert report["uid"] != 0, "The image must run as a non-root user"
    assert report["missing_imports"] == []
    assert report["forbidden_dependencies"] == []
    assert report["forbidden_paths_present"] == 0
    assert report["forbidden_source_artifacts"] == 0
    assert report["global_site_packages"] == []
    assert report["ensurepip_present"] is False
    assert report["privileged_executables"] == 0


def test_runtime_is_live_but_unready_without_external_dependencies(runtime_container):
    network = docker("container", "inspect", runtime_container,
                     "--format", "{{.HostConfig.NetworkMode}}")
    assert network.returncode == 0
    assert network.stdout.strip() == "none"

    report = report_from(docker("exec", runtime_container, "python", "-c", HEALTH_PROBE))

    assert report == {"livez": 200, "readyz": 503}

def test_image_discovers_migration_head_from_its_default_working_directory(runtime_container):
    result = docker("exec", runtime_container, "alembic", "-c", "/app/backend/alembic.ini", "heads")
    assert result.returncode == 0, "Image migration configuration must resolve independently of cwd"
    heads = result.stdout.strip().splitlines()
    assert len(heads) == 1 and heads[0].endswith("(head)")
