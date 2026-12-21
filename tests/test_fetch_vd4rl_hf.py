"""scripts/fetch_vd4rl_hf.sh against a local HTTP server standing in for Hugging Face (no network, no simulator)."""
import hashlib
import json
import os
import shutil
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_vd4rl_hf.sh"
REPO = "conglu/vd4rl"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("curl") is None, reason="needs bash + curl")


class _Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # record instead of printing
        self.server.hits.append(self.path)


@pytest.fixture
def mirror(tmp_path):
    """(base_url, site_dir, hits): an empty site; `_publish` fills it."""
    site = tmp_path / "site"; site.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Handler, directory=str(site)))
    srv.hits = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", site, srv.hits
    srv.shutdown(); srv.server_close()


def _publish(site: Path, task: str, dataset: str, files: dict[str, bytes], lie_about: str | None = None):
    """Write the tree listing and the files the way the Hub serves them. `lie_about`: list a wrong sha for that file."""
    folder = f"vd4rl/main/{task}/{dataset}/64px"
    entries = [{"type": "directory", "path": f"{folder}/sub", "size": 0}]  # non-files are ignored
    for name, body in files.items():
        sha = hashlib.sha256(body + (b"x" if name == lie_about else b"")).hexdigest()
        entries.append({"type": "file", "path": f"{folder}/{name}", "size": len(body), "lfs": {"oid": sha, "size": len(body)}})
        f = site / "datasets" / REPO / "resolve/main" / folder / name
        f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(body)
    listing = site / "api/datasets" / REPO / "tree/main" / folder
    listing.parent.mkdir(parents=True, exist_ok=True); listing.write_text(json.dumps(entries))


def _run(root: Path, base: str, *args, **env):
    e = {**os.environ, "VD4RL_ROOT": str(root), "VD4RL_HF_BASE": base, "VD4RL_ALLOW_LOCAL": "1", "VD4RL_RETRIES": "1",
         "VD4RL_RETRY_WAIT": "0", **env}
    return subprocess.run(["bash", str(SCRIPT), *args], env=e, capture_output=True, text=True, timeout=60)


FILES = {"a-501.npz": b"episode a" * 50, "b-501.npz": b"episode b" * 70}


def test_fetches_verifies_and_marks_complete(tmp_path, mirror):
    base, site, _ = mirror
    _publish(site, "cheetah_run", "medium", FILES)
    r = _run(tmp_path / "data", base, "cheetah_run", "medium")
    dest = tmp_path / "data/main/cheetah_run/medium/64px"
    assert r.returncode == 0, r.stderr
    assert {p.name: p.read_bytes() for p in dest.glob("*.npz")} == FILES
    assert (dest / ".complete").exists()
    assert f"fetched: {dest}" in r.stdout and "npz files: 2" in r.stdout
    assert "Hugging Face mirror" in r.stdout  # the copy is named, so a log shows which one a cache was built from


def test_checksum_mismatch_fails_and_leaves_no_bad_file(tmp_path, mirror):
    base, site, _ = mirror
    _publish(site, "cheetah_run", "medium", FILES, lie_about="b-501.npz")
    r = _run(tmp_path / "data", base, "cheetah_run", "medium")
    dest = tmp_path / "data/main/cheetah_run/medium/64px"
    assert r.returncode == 1
    assert "b-501.npz" in r.stderr and "sha256" in r.stderr
    assert not (dest / ".complete").exists()
    assert [p.name for p in dest.glob("*.npz")] == ["a-501.npz"]  # the good file is kept for a resume, the bad one is not


def test_complete_marker_short_circuits_without_network(tmp_path, mirror):
    base, site, hits = mirror
    _publish(site, "cheetah_run", "medium", FILES)
    assert _run(tmp_path / "data", base, "cheetah_run", "medium").returncode == 0
    r = _run(tmp_path / "data", "http://127.0.0.1:9", "cheetah_run", "medium")  # nothing listens on :9
    assert r.returncode == 0 and "already present" in r.stdout and "npz files: 2" in r.stdout


def test_resume_skips_verified_files(tmp_path, mirror):
    base, site, hits = mirror
    _publish(site, "cheetah_run", "medium", FILES)
    dest = tmp_path / "data/main/cheetah_run/medium/64px"; dest.mkdir(parents=True)
    (dest / "a-501.npz").write_bytes(FILES["a-501.npz"])
    r = _run(tmp_path / "data", base, "cheetah_run", "medium")
    assert r.returncode == 0, r.stderr
    assert not any("resolve" in h and "a-501.npz" in h for h in hits)
    assert any("resolve" in h and "b-501.npz" in h for h in hits)


def test_refuses_a_directory_holding_files_not_in_the_mirror(tmp_path, mirror):
    """A Drive-only episode in the folder means two copies are being mixed; dataset content is in no cache key."""
    base, site, hits = mirror
    _publish(site, "cheetah_run", "medium", FILES)
    dest = tmp_path / "data/main/cheetah_run/medium/64px"; dest.mkdir(parents=True)
    (dest / "drive-only-501.npz").write_bytes(b"other copy")
    r = _run(tmp_path / "data", base, "cheetah_run", "medium")
    assert r.returncode == 1
    assert "drive-only-501.npz" in r.stderr and "not in the mirror listing" in r.stderr
    assert not (dest / ".complete").exists()
    assert not any("resolve" in h for h in hits)  # nothing downloaded into a mixed folder


def test_setting_absent_from_the_mirror_is_an_error(tmp_path, mirror):
    base, site, _ = mirror
    r = _run(tmp_path / "data", base, "walker_walk", "medium")
    assert r.returncode == 1 and "walker_walk/medium" in r.stderr
    assert not list((tmp_path / "data").rglob("*.npz")) and not list((tmp_path / "data").rglob(".complete"))


def test_mixed_falls_back_to_medium_replay(tmp_path, mirror):
    base, site, _ = mirror
    _publish(site, "cheetah_run", "medium_replay", FILES)
    r = _run(tmp_path / "data", base, "cheetah_run", "mixed")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "data/main/cheetah_run/medium_replay/64px/.complete").exists()


def test_refuses_under_users_home_without_override(tmp_path, mirror):
    base, site, hits = mirror
    _publish(site, "cheetah_run", "medium", FILES)
    r = _run(tmp_path / "data", base, "cheetah_run", "medium", VD4RL_ALLOW_LOCAL="0", HOME="/Users/someone")
    assert r.returncode == 1 and "refusing" in r.stderr and not hits


def test_bad_arguments_exit_2(tmp_path, mirror):
    base, _, _ = mirror
    assert _run(tmp_path / "data", base, "cheetah_run").returncode == 2
    assert _run(tmp_path / "data", base, "cheetah_run", "../etc").returncode == 2
