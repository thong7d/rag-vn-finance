"""Declared source/lock identity baked into an image by the trusted build process."""
import argparse
import os
import re
from pathlib import Path

from rag_release.manifest import BuildSpec, canonical_bytes, file_sha256


def write_image_build(path: Path, *, git_commit: str, lock_path: Path) -> BuildSpec:
    """Single image-build writer. An existing metadata file is never overwritten."""
    try:
        if not isinstance(git_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", git_commit):
            raise ValueError("Invalid source commit")
        lock = Path(lock_path)
        if lock.is_symlink() or not lock.is_file():
            raise ValueError("Packaged lock must be a regular file")
        build = BuildSpec(git_commit=git_commit, lock_sha256=file_sha256(lock))
        target = Path(path)
        with target.open("xb") as output:
            output.write(canonical_bytes(build.model_dump(mode="json")))
            output.flush()
            os.fsync(output.fileno())
        target.chmod(0o444)
        return build
    except (ValueError, OSError, TypeError):
        raise ValueError("Invalid image build inputs") from None


def read_image_build(path: Path, *, lock_path: Path) -> BuildSpec:
    """Read image-owned metadata and verify the actual packaged dependency lock."""
    try:
        target, lock = Path(path), Path(lock_path)
        if target.is_symlink() or not target.is_file() or lock.is_symlink() or not lock.is_file():
            raise ValueError("Image identity files must be regular")
        with target.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError("Oversized image build metadata")
        build = BuildSpec.model_validate_json(raw)
        if build.lock_sha256 != file_sha256(lock):
            raise ValueError("Packaged lock differs from build metadata")
        return build
    except (ValueError, OSError, TypeError, RecursionError):
        raise ValueError("Invalid image build identity") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_image_build(args.output, git_commit=args.git_commit, lock_path=args.lock)
    except ValueError:
        parser.exit(1, "Invalid image build inputs\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
