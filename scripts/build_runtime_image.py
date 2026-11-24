"""Build committed source through a directory context so Docker applies .dockerignore."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]


def extract_context(archive: Path, destination: Path) -> None:
    """Extract regular Git archive files into a new task-owned directory only."""
    if destination.exists() or destination.is_symlink():
        raise ValueError("Build context must be a new directory")
    destination.mkdir(parents=True)
    base = destination.resolve()
    with tarfile.open(archive) as source:
        members = source.getmembers()
        for item in members:
            name = PurePosixPath(item.name)
            if (name.is_absolute() or ".." in name.parts or ":" in item.name or "\\" in item.name
                    or not (item.isfile() or item.isdir())
                    or not (base / Path(*name.parts)).resolve().is_relative_to(base)):
                raise ValueError("Unsafe committed build archive")
        for item in members:
            target = base / Path(*PurePosixPath(item.name).parts)
            if item.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(item) as stream, target.open("xb") as output:
                shutil.copyfileobj(stream, output)


def docker_build_command(context: Path, *, commit: str, image: str, iidfile: Path) -> list[str]:
    context = context.resolve()
    return ["docker", "build", "--load", "--file", str(context / "backend/Dockerfile"),
            "--build-arg", "VCS_REF=" + commit, "--tag", image, "--iidfile", str(iidfile),
            "--progress", "plain", str(context)]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_image(*, output: Path, commit: str | None = None, image: str | None = None) -> dict:
    started = time.monotonic()
    builder_source = Path(__file__).read_bytes()
    builder_hash = hashlib.sha256(builder_source).hexdigest()
    if commit is None:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Build source must be a full commit")
    kind = subprocess.check_output(["git", "cat-file", "-t", commit], cwd=ROOT,
                                   text=True, timeout=30).strip()
    if kind != "commit":
        raise ValueError("Build source object must be a commit")
    image = image or "finance-news-runtime:build-" + commit[:12]
    output = output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "builder-source.py.txt").open("xb") as stream:
        stream.write(builder_source)
    archive = output / "source.tar"
    subprocess.run(["git", "archive", "--format=tar", "--output", str(archive), commit],
                   cwd=ROOT, check=True, timeout=120, capture_output=True)
    log = output / "build.log"
    iidfile = output / "image-id.txt"
    # Verify the absolute cleanup target is contained in this explicitly named
    # output before TemporaryDirectory can recursively remove its staging area.
    with tempfile.TemporaryDirectory(prefix="context-", dir=output.resolve()) as temporary:
        staging = Path(temporary).resolve()
        if not staging.is_relative_to(output.resolve()):
            raise ValueError("Build staging escaped its output directory")
        context = staging / "source"
        extract_context(archive, context)
        with log.open("wb") as stream:
            subprocess.run(docker_build_command(context, commit=commit, image=image, iidfile=iidfile), cwd=context,
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=900)
    iid = iidfile.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", iid):
        raise ValueError("Build did not produce an immutable image ID")
    inspected = json.loads(subprocess.check_output(
        ["docker", "image", "inspect", iid], cwd=ROOT, timeout=30, text=True,
    ))[0]
    if inspected["Config"]["Labels"].get("org.opencontainers.image.revision") != commit:
        raise ValueError("Built image source label differs")
    if Path(__file__).read_bytes() != builder_source:
        raise ValueError("Builder source changed during execution")
    report = {
        "schema_version": 1, "observed_at": datetime.now(timezone.utc).isoformat(),
        "operation": "build-runtime-from-committed-directory-context", "source_commit": commit,
        "image_tag": image, "build_iid": iid, "image_id": inspected["Id"],
        "repo_digests": inspected.get("RepoDigests", []),
        "archive_sha256": sha256(archive), "build_log_sha256": sha256(log),
        "builder_sha256": builder_hash, "elapsed_seconds": round(time.monotonic() - started, 3),
        "limits": "Local build only; image acceptance, security/quality gates, signing and deployment remain separate.",
    }
    (output / "build-report.json").write_text(json.dumps(report, sort_keys=True, separators=(",", ":")),
                                            encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory for immutable build evidence")
    parser.add_argument("--commit", help="Full source commit; defaults to the current HEAD")
    parser.add_argument("--tag", help="Local image tag")
    args = parser.parse_args(argv)
    try:
        report = build_image(output=args.output, commit=args.commit, image=args.tag)
    except (ValueError, OSError, subprocess.SubprocessError, tarfile.TarError):
        parser.exit(1, "Runtime build failed; inspect the build output directory.\n")
    print(json.dumps({key: report[key] for key in ("image_id", "image_tag", "source_commit")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
