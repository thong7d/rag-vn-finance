"""Kernel lock ownership spans processes and survives an owner's abrupt exit."""
from pathlib import Path
import subprocess
import sys

from rag_release.eval_resume import _writer_lock


def test_cross_process_lock_refusal_and_release_after_abrupt_owner_exit(tmp_path):
    path = tmp_path / 'checkpoint.lock'
    script = '''
import os,sys
from pathlib import Path
from rag_release.eval_resume import _writer_lock
try:
    with _writer_lock(Path(sys.argv[1])):
        print('acquired',flush=True)
        os._exit(0)
except ValueError:
    print('busy',flush=True)
    sys.exit(2)
'''
    def child():
        return subprocess.run([sys.executable, '-c', script, str(path)],
                              cwd=Path(__file__).resolve().parents[2], capture_output=True,
                              text=True, timeout=20)

    with _writer_lock(path):
        result = child()
        assert result.returncode == 2 and result.stdout.strip() == 'busy', result.stderr
    result = child()
    assert result.returncode == 0 and result.stdout.strip() == 'acquired', result.stderr
    with _writer_lock(path):
        assert path.exists()
