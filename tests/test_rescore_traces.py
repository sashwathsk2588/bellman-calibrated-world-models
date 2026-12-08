"""scripts/rescore_traces.py: saved torso-zz traces (`zz_sigma*.npz`, run A / G1) re-scored on the one shared flip
rule, CPU only, through `bc_frozen_latents.episode_flags` / `summarize`. Synthetic traces throughout (built like
`test_flip_report._episode`); no JAX compilation, no simulator."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from bcwm.eval import flips


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "rescore_traces.py"
    spec = importlib.util.spec_from_file_location("rescore_traces_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _upright(n=200):
    return np.full(n, 0.95)


def _on_back(n=200):
    zz = _upright(n)
    zz[50:] = -1.0
    return zz


def _reared(n=200):
    zz = _upright(n)
    zz[50:] = 0.07
    return zz


def _write(d, sigma, step, eps: list[np.ndarray], scores):
    """One trace file exactly as `bc_frozen_latents.py` writes it (`--save-dir`)."""
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"zz_sigma{sigma:g}_{step:07d}.npz"
    np.savez(path, score=np.asarray(scores, np.float64), **{f"ep{j:04d}": e.astype(np.float32) for j, e in enumerate(eps)})
    return path


def test_labels_match_the_shared_rule(tmp_path):
    rt = _script()
    row = rt.rescore_file(_write(tmp_path, 0, 10000, [_upright(), _on_back(), _reared()], [50, 5, 10]))
    assert row["flip_rate"] == pytest.approx(2 / 3)          # on its back AND the reared-vertical stuck pose
    assert row["on_back_rate"] == pytest.approx(1 / 3)       # only the on-back one is below zz 0
    assert row["n_unflipped"] == 1
    assert row["score_unflipped"] == pytest.approx(50)
    assert row["score"] == pytest.approx(65 / 3)
    assert row["flip_rule"] == flips.FLIP_RULE
    assert row["feat_noise"] == 0.0 and row["step"] == 10000
    assert set(row) == set(rt.ROW_FIELDS)


def test_old_rule_disagreement_is_real(tmp_path):
    """zz 0.4 throughout: flipped under the old median<0.5 rule, upright under the shared <0.3 one. The re-score
    can therefore change the number, which is the reason it exists."""
    rt = _script()
    row = rt.rescore_file(_write(tmp_path, 0, 10000, [np.full(200, 0.4)], [30]))
    assert row["flip_rate"] == 0.0
    assert row["on_back_rate"] == 0.0


def test_rows_sorted_and_parsed(tmp_path):
    rt = _script()
    for sigma in (0.3, 0, 0.1):
        for step in (25000, 10000):
            _write(tmp_path, sigma, step, [_upright()], [40])
    rows = rt.rescore_dir(tmp_path)
    assert [(r["feat_noise"], r["step"]) for r in rows] == [
        (0.0, 10000), (0.0, 25000), (0.1, 10000), (0.1, 25000), (0.3, 10000), (0.3, 25000)]
    assert all(isinstance(r["feat_noise"], float) for r in rows)   # "0.1" in the name parsed as a float
    assert all(isinstance(r["step"], int) for r in rows)


def test_nonfinite_trace_is_refused(tmp_path, capsys):
    """A NaN trace (crashed episode) is an error naming the file and episode, never a reward-proxy label: the
    `.npz` holds no rewards."""
    rt = _script()
    bad = _upright()
    bad[120] = np.nan
    traces = tmp_path / "tr"
    _write(traces, 0, 10000, [_upright(), bad], [50, 40])
    assert rt.main(["--traces", str(traces), "--out", str(tmp_path / "out.csv")]) == 2
    err = capsys.readouterr().err
    assert "zz_sigma0_0010000.npz" in err and "ep0001" in err
    assert not (tmp_path / "out.csv").exists()


def test_score_trace_count_mismatch_is_refused(tmp_path, capsys):
    """A partially written `.npz` (3 traces, 2 scores) is refused, naming the file."""
    rt = _script()
    traces = tmp_path / "tr"
    _write(traces, 0, 10000, [_upright(), _upright(), _on_back()], [50, 40])
    assert rt.main(["--traces", str(traces), "--out", str(tmp_path / "out.csv")]) == 2
    assert "zz_sigma0_0010000.npz" in capsys.readouterr().err


def test_noncontiguous_episode_keys_are_refused(tmp_path, capsys):
    """`score[j]` belongs to `ep{j:04d}`: keys `ep0000`, `ep0002` with 2 scores pass a bare count check but leave
    `score[1]` paired with no trace, so they are refused, naming the file. `_write` only makes contiguous keys."""
    rt = _script()
    traces = tmp_path / "tr"
    traces.mkdir()
    np.savez(traces / "zz_sigma0_0010000.npz", score=np.asarray([50, 5], np.float64),
             ep0000=_upright().astype(np.float32), ep0002=_on_back().astype(np.float32))
    assert rt.main(["--traces", str(traces), "--out", str(tmp_path / "out.csv")]) == 2
    assert "zz_sigma0_0010000.npz" in capsys.readouterr().err
    assert not (tmp_path / "out.csv").exists()


def test_parent_dir_points_at_s0(tmp_path, capsys):
    """The G1 path trap: `--traces runs/bc_g1` (the parent) must exit 2 pointing at `s0/`, not report 0 rows."""
    rt = _script()
    run = tmp_path / "run"
    _write(run / "s0", 0, 10000, [_upright()], [50])
    assert rt.main(["--traces", str(run), "--out", str(tmp_path / "out.csv")]) == 2
    # pytest names tmp_path after this test (`..._at_s0N`), so strip it before looking for the hint
    err = capsys.readouterr().err.replace(str(tmp_path), "<tmp>")
    assert "s0" in err
    assert not (tmp_path / "out.csv").exists()


def test_out_inside_input_is_refused(tmp_path):
    """The volume mounts read-write: an `--out` under the traces directory is refused before anything is read."""
    rt = _script()
    traces = tmp_path / "tr"
    _write(traces, 0, 10000, [_upright()], [50])
    assert rt.main(["--traces", str(traces), "--out", str(traces / "x.csv")]) == 2
    assert not (traces / "x.csv").exists()


def test_main_writes_csv(tmp_path):
    rt = _script()
    traces = tmp_path / "tr"
    _write(traces, 0, 10000, [_upright(), _on_back()], [50, 5])
    _write(traces, 0, 25000, [_upright(), _reared()], [45, 10])
    out = tmp_path / "out.csv"
    assert rt.main(["--traces", str(traces), "--out", str(out)]) == 0
    with open(out, newline="") as f:
        lines = list(csv.reader(f))
    assert lines[0] == list(rt.ROW_FIELDS)
    assert len(lines) == 1 + 2                                # one line per trace file


# --------------------------------------------------------------------------- Task 2: --old-csv
OLD_FIELDS = ("feat_noise", "step", "n_episodes", "score", "flip_rate", "on_back_rate")   # a subset of the real header


def _write_old(path, rows):
    """An old `bc_frozen_latents` CSV: one row per (feat_noise, step), no `flip_rule` column."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OLD_FIELDS)
        w.writeheader()
        for feat_noise, step, score, flip_rate, on_back_rate in rows:
            w.writerow({"feat_noise": repr(float(feat_noise)), "step": step, "n_episodes": 2, "score": repr(score),
                        "flip_rate": flip_rate, "on_back_rate": on_back_rate})
    return path


def _two_cells(traces, sigma=0):
    """Two trace files; both mean scores are 27.5 exactly, and the new flip_rate is 0.5 in each."""
    _write(traces, sigma, 10000, [_upright(), _on_back()], [50, 5])
    _write(traces, sigma, 25000, [_upright(), _reared()], [45, 10])


def _old_args(traces, out, old):
    return ["--traces", str(traces), "--out", str(out), "--old-csv", str(old)]


def test_old_csv_join_adds_old_rates(tmp_path):
    rt = _script()
    traces, out = tmp_path / "tr", tmp_path / "out.csv"
    _two_cells(traces)
    old = _write_old(tmp_path / "old.csv", [(0, 10000, 27.5, 0.25, 0.1), (0, 25000, 27.5, 0.75, 0.2)])
    assert rt.main(_old_args(traces, out, old)) == 0
    with open(out, newline="") as f:
        r = csv.DictReader(f)
        assert r.fieldnames == [*rt.ROW_FIELDS, "old_flip_rate", "old_on_back_rate"]
        rows = {int(row["step"]): row for row in r}
    assert set(rows) == {10000, 25000}
    assert float(rows[10000]["old_flip_rate"]) == 0.25 and float(rows[25000]["old_flip_rate"]) == 0.75
    assert float(rows[10000]["old_on_back_rate"]) == 0.1 and float(rows[25000]["old_on_back_rate"]) == 0.2
    assert float(rows[10000]["flip_rate"]) == 0.5 and float(rows[25000]["flip_rate"]) == 0.5   # new, from traces


def test_old_csv_mismatch_exits_3(tmp_path, capsys):
    """Same key, different mean score: the trace file is not the checkpoint the old row describes."""
    rt = _script()
    traces, out = tmp_path / "tr", tmp_path / "out.csv"
    _two_cells(traces, sigma=0.1)
    old = _write_old(tmp_path / "old.csv", [(0.1, 10000, 27.5, 0.25, 0.1), (0.1, 25000, 28.0, 0.75, 0.2)])
    assert rt.main(_old_args(traces, out, old)) == 3
    err = capsys.readouterr().err.replace(str(tmp_path), "<tmp>")
    assert "0.1" in err and "25000" in err                  # names the (feat_noise, step) that failed
    assert not out.exists()


def test_old_csv_missing_checkpoint_exits_3(tmp_path):
    rt = _script()
    traces, out = tmp_path / "tr", tmp_path / "out.csv"
    _two_cells(traces)
    old = _write_old(tmp_path / "old.csv", [(0, 10000, 27.5, 0.25, 0.1)])              # no 25000 row
    assert rt.main(_old_args(traces, out, old)) == 3
    assert not out.exists()


def test_old_csv_extra_checkpoint_exits_3(tmp_path):
    """One-to-one: an old row with no trace file (e.g. run A's CSV given for G1's traces) is a mismatch too."""
    rt = _script()
    traces, out = tmp_path / "tr", tmp_path / "out.csv"
    _two_cells(traces)
    old = _write_old(tmp_path / "old.csv", [(0, 10000, 27.5, 0.25, 0.1), (0, 25000, 27.5, 0.75, 0.2),
                                            (0, 50000, 30.0, 0.5, 0.3)])               # no 50000 trace
    assert rt.main(_old_args(traces, out, old)) == 3
    assert not out.exists()


def test_real_old_csvs_parse():
    """Pins the real file format: rows synthesized from run A's own (feat_noise, step, score) join all 12."""
    rt = _script()
    path = Path(__file__).resolve().parents[1] / "runs" / "bc_noise" / "s0.csv"
    with open(path, newline="") as f:
        old = list(csv.DictReader(f))
    rows = [{k: None for k in rt.ROW_FIELDS} | {"feat_noise": float(o["feat_noise"]), "step": int(o["step"]),
                                                "score": float(o["score"]), "flip_rule": flips.FLIP_RULE}
            for o in old]
    joined = rt.join_old(rows, path)
    assert len(joined) == 12
    by_key = {(float(o["feat_noise"]), int(o["step"])): o for o in old}
    for j in joined:
        o = by_key[(j["feat_noise"], j["step"])]
        assert float(j["old_flip_rate"]) == float(o["flip_rate"])
        assert float(j["old_on_back_rate"]) == float(o["on_back_rate"])


def test_corrupt_npz_is_refused(tmp_path, capsys):
    """A truncated write (the first bytes of a valid `.npz`) is refused with exit 2 naming the file, not an
    uncaught `BadZipFile` / `OSError` traceback; nothing is written."""
    rt = _script()
    traces, out = tmp_path / "tr", tmp_path / "out.csv"
    good = _write(traces, 0, 10000, [_upright()], [50])
    (traces / "zz_sigma0_0025000.npz").write_bytes(good.read_bytes()[:40])
    assert rt.main(["--traces", str(traces), "--out", str(out)]) == 2
    assert "zz_sigma0_0025000.npz" in capsys.readouterr().err
    assert not out.exists()
