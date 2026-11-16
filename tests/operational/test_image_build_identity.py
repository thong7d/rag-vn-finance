"""Image-owned build identity must agree with the packaged lock and OCI source label."""
from tests.operational.test_runtime_image import (
    docker, report_from, runtime_container as runtime_container, runtime_image as runtime_image,
)

PROBE = r'''
import json
import os
from pathlib import Path
from rag_release.build_identity import read_image_build
path = Path("/app/build-info.json")
build = read_image_build(path, lock_path=Path("/app/uv.lock"))
print(json.dumps({
    "build": build.model_dump(mode="json"),
    "metadata_writable": os.access(path, os.W_OK),
    "parent_writable": os.access(path.parent, os.W_OK),
    "lock_writable": os.access("/app/uv.lock", os.W_OK),
}))
'''


def test_runtime_build_pair_matches_oci_label_and_readonly_packaged_lock(runtime_image,runtime_container):
    report = report_from(docker("exec",runtime_container,"python","-c",PROBE))
    label = docker("image","inspect",runtime_image,
                   "--format",'{{index .Config.Labels "org.opencontainers.image.revision"}}')
    assert label.returncode == 0
    assert report["build"]["git_commit"] == label.stdout.strip()
    assert len(label.stdout.strip()) == 40
    assert report["metadata_writable"] is False
    assert report["parent_writable"] is False
    assert report["lock_writable"] is False
