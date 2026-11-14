import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import bcwm.pipeline.pilot as pilot
from bcwm.config import Config
from bcwm.data.vd4rl import _AUTO
from bcwm.eval.diagnostic import KEYS
from bcwm.pipeline.costlog import BudgetExceeded, CostLedger
from bcwm.pipeline.pilot import decide_pilot, pooled_std
from bcwm.pipeline.run import run_stamp

CFG = replace(Config.tiny(), agent_steps=20, ckpt_every=10)


# --------------------------------------------------------------------------- decision rule
def test_continue():
    assert decide_pilot([60, 62, 61], [40, 42, 41], (0.4, 0.2, 0.6)) == "CONTINUE"


def test_mixed_returns_only():
    assert decide_pilot([60, 62, 61], [40, 42, 41], (0.05, -0.1, 0.2)) == "MIXED"


def test_mixed_diag_only():
    assert decide_pilot([41, 42, 40], [40, 42, 41], (0.4, 0.2, 0.6)) == "MIXED"


def test_pivot():
    assert decide_pilot([41, 42, 40], [40, 42, 41], (0.1, -0.1, 0.3)) == "PIVOT"


def test_diag_win_needs_both_conditions():
    # point estimate above 0.2 but CI low end not above 0: no diag win
    assert decide_pilot([41, 42, 40], [40, 42, 41], (0.4, 0.0, 0.6)) == "PIVOT"
    # CI low end above 0 but point estimate not above 0.2
    assert decide_pilot([41, 42, 40], [40, 42, 41], (0.2, 0.1, 0.6)) == "PIVOT"


def test_pooled_std_is_sample_std_over_the_union():
    ours, ens = [60.0, 62.0, 61.0], [40.0, 42.0, 41.0]
    assert pooled_std(ours, ens) == pytest.approx(np.std(ours + ens, ddof=1))


def test_returns_win_is_measured_against_the_union_not_the_within_arm_std():
    # each arm has std 1.0; the union has std ~1.05 because the means differ; the gap sits in between
    ours, ens = [42.02, 41.02, 43.02], [41.0, 40.0, 42.0]
    gap = np.mean(ours) - np.mean(ens)
    assert np.std(ours, ddof=1) < gap < pooled_std(ours, ens)
    assert decide_pilot(ours, ens, (0.0, -1.0, 1.0)) == "PIVOT"


def test_pooled_std_zero_spread_edge_cases():
    # identical values everywhere: std 0, gap 0, and 0 > 0 is False
    assert pooled_std([5.0, 5.0], [5.0, 5.0]) == 0.0
    assert decide_pilot([5.0, 5.0], [5.0, 5.0], (0, -1, 1)) == "PIVOT"
    # arms that differ have a positive union std (0.577 here) and a gap of 1 beats it
    assert decide_pilot([6.0, 6.0], [5.0, 5.0], (0, -1, 1)) == "MIXED"
    # a single seed per arm still has a sample std over the union of two values
    assert pooled_std([3.0], [1.0]) == pytest.approx(np.std([3.0, 1.0], ddof=1))


@pytest.mark.parametrize("ours,ens", [([], []), ([1.0], []), ([float("nan"), 1.0], [1.0, 2.0])])
def test_decide_rejects_unusable_scores(ours, ens):
    with pytest.raises(ValueError):
        decide_pilot(ours, ens, (0.4, 0.2, 0.6))


# --------------------------------------------------------------------------- fake metrics + report
ARMS = ("ours", "ensemble", "base")
FINAL = {"ours": 60.0, "ensemble": 40.0, "base": 20.0}


def _row(arm, seed, step, rng, final_score, **over):
    gap = float(rng.normal())
    row = {"arm": arm, "task": "cheetah_run", "dataset": "medium", "seed": seed, "step": step,
           "score": final_score + seed, "gap": gap, "mean_len": 3.0, "zero_len_frac": 0.1,
           "threshold": 0.5}
    # the Bellman error tracks the gap, the latent error does not
    row.update({k: float(rng.normal()) for k in KEYS})
    row["oracle_bellman_err"] = gap + 0.1 * float(rng.normal())
    row["v_scale"] = float(rng.uniform(0.5, 2.0))
    row["start_q"] = float(rng.normal())
    row["nonfinite"] = []
    row.update(over)
    return row


def write_fake_runs(out_root: Path, steps=(10, 20), nulls=True, **over_by_arm):
    rng = np.random.default_rng(0)
    for arm in ARMS:
        for seed in range(3):
            d = out_root / arm / f"s{seed}"
            d.mkdir(parents=True)
            rows = []
            for step in steps:
                over = dict(over_by_arm.get(arm, {}))
                rows.append(_row(arm, seed, step, rng, FINAL[arm], **over))
            if nulls:  # NaN diagnostics are written as null, and listed under `nonfinite`
                if arm != "ensemble":
                    for r in rows:
                        r["ens_disagreement"] = None
                        r["nonfinite"] = ["ens_disagreement"]
                if arm == "base":
                    for r in rows:
                        r["oracle_pred_err"] = r["deploy_pred_err"] = r["threshold"] = None
                rows[0]["deploy_pixel_err"] = None
            (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_report(tmp_path, ledger_usd=12.5, agent_steps=20, **kw):
    out_root = tmp_path / "runs"
    write_fake_runs(out_root, **kw)
    ledger = CostLedger(tmp_path / "ledger.csv")
    if ledger_usd:
        ledger.record("r", "phase1", ledger_usd / 0.55, 0.55)
    out = tmp_path / "results" / "pilot.md"
    text = pilot.write_report(out_root, ledger, out, agent_steps)
    assert out.read_text() == text
    return text


def test_report_renders_from_fake_metrics(tmp_path):
    text = make_report(tmp_path)
    assert re.search(r"^\*\*Verdict: (CONTINUE|MIXED|PIVOT)\*\*$", text, re.M)
    # ours - ensemble = 20 vs pooled std of {60,61,62,40,41,42} ~ 11 -> returns win; the Bellman error
    # tracks the gap and the latent error is noise -> diag win -> CONTINUE
    assert "**Verdict: CONTINUE**" in text
    # per-arm final score, mean +- sample std over seeds (scores 60, 61, 62)
    assert "61.00 ± 1.00" in text
    # every published baseline for cheetah_run / medium and the best column
    for name, v in [("BC", "51.6"), ("DrQ+BC", "53.0"), ("CQL", "40.9"), ("LOMPO", "16.4"),
                    ("Offline DV2", "17.2"), ("best", "53.0")]:
        assert re.search(rf"\|\s*{re.escape(name)}[^|]*\|\s*{re.escape(v)}", text), name
    # imagined length / zero_len_frac per arm
    assert "3.00" in text and "0.100" in text
    # every diagnostic metric has a row, with the dropped counts
    for k in KEYS:
        assert k in text
    # the first checkpoint of each of the 9 runs has a null deploy_pixel_err: 9 dropped, 9 used
    assert re.search(r"\| deploy_pixel_err \|[^\n]*\| 9 \| 9 \|\n", text)
    # spend
    assert "$12.50" in text


def test_coverage_section_is_exploratory_and_leaves_the_verdict_and_diag_table_unchanged(tmp_path):
    from bcwm.eval.diagnostic import COVERAGE_KEYS
    base = make_report(tmp_path / "a")
    cov = {k: 0.5 for k in COVERAGE_KEYS}
    text = make_report(tmp_path / "b", ours=cov)
    head = lambda t: t.split("## Coverage (exploratory)")[0]
    assert head(text) == head(base)  # scores, diagnostic table, decision statistic and verdict are unchanged
    assert not any(k in head(text) for k in COVERAGE_KEYS)
    lines = text.split("## Coverage (exploratory)")[1].split("## Watch")[0].splitlines()
    assert "nominal 1 − alpha = 0.90" in "\n".join(lines)
    assert next(l for l in lines if l.startswith("| ours |")) == "| ours | 0.500 | 0.500 | 0.500 | 0.500 | 6 / 6 |"
    # runs written before the columns existed: n/a, no crash
    assert next(l for l in lines if l.startswith("| base |")) == "| base | n/a | n/a | n/a | n/a | 0 / 6 |"


def test_report_adds_v_scale_normalized_bellman_correlations_but_decides_on_the_raw_one(tmp_path):
    from bcwm.eval.diagnostic import spearman_ci
    text = make_report(tmp_path)
    runs = pilot.load_runs(tmp_path / "runs")
    rows = [r for arm in ARMS for seed in range(3) for r in runs[(arm, seed)]]
    for k in ("oracle_bellman_err", "deploy_bellman_err"):
        line = next(l for l in text.splitlines() if l.startswith(f"| {k} / v_scale |"))
        rho = spearman_ci([r[k] / r["v_scale"] for r in rows], [r["gap"] for r in rows])[0]
        assert f"| {rho:.3f} |" in line and line.rstrip().endswith("| 18 | 0 |")
    # the decision statistic is still the raw rho(oracle_bellman_err) - rho(oracle_latent_err)
    assert "ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap)" in text


def test_pilot_report_lists_td_residual(tmp_path):
    """Both TD-residual keys get a raw row and a v_scale-normalized row; the decision statistic is unchanged."""
    from bcwm.eval.diagnostic import spearman_ci
    assert {"oracle_td_residual", "deploy_td_residual"} <= set(KEYS) and {
        "oracle_td_residual", "deploy_td_residual"} <= set(pilot.NORMALIZED)
    text = make_report(tmp_path)
    runs = pilot.load_runs(tmp_path / "runs")
    rows = [r for arm in ARMS for seed in range(3) for r in runs[(arm, seed)]]
    for k in ("oracle_td_residual", "deploy_td_residual"):
        assert any(l.startswith(f"| {k} |") for l in text.splitlines()), k
        line = next(l for l in text.splitlines() if l.startswith(f"| {k} / v_scale |"))
        rho = spearman_ci([r[k] / r["v_scale"] for r in rows], [r["gap"] for r in rows])[0]
        assert f"| {rho:.3f} |" in line
    assert "ρ(oracle_bellman_err, gap) − ρ(oracle_latent_err, gap)" in text


def test_report_normalized_rows_drop_rows_without_a_positive_v_scale(tmp_path):
    text = make_report(tmp_path, ours={"v_scale": None}, base={"v_scale": 0.0})
    line = next(l for l in text.splitlines() if l.startswith("| oracle_bellman_err / v_scale |"))
    assert line.rstrip().endswith("| 6 | 12 |")


def test_report_nulls_are_dropped_per_statistic(tmp_path):
    text = make_report(tmp_path)
    row = next(l for l in text.splitlines() if l.startswith("| ens_disagreement"))
    # 18 pooled rows; only the ensemble arm's 6 have a value, so 12 are dropped
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[-2:] == ["6", "12"]               # rows used, rows dropped
    assert "insufficient data" not in row


def test_report_insufficient_data_instead_of_crash(tmp_path):
    text = make_report(tmp_path, nulls=False, ensemble={"ens_disagreement": None},
                       ours={"ens_disagreement": None}, base={"ens_disagreement": None})
    row = next(l for l in text.splitlines() if l.startswith("| ens_disagreement"))
    assert "insufficient data" in row
    assert re.search(r"^\*\*Verdict: ", text, re.M)


def test_report_unavailable_decision_statistic_falls_back_to_no_diag_win(tmp_path):
    text = make_report(tmp_path, nulls=False, ours={"oracle_bellman_err": None},
                       ensemble={"oracle_bellman_err": None}, base={"oracle_bellman_err": None})
    assert "decision statistic unavailable" in text
    assert "diag_win = False" in text
    # returns win only -> MIXED
    assert "**Verdict: MIXED**" in text


def test_report_watch_flags_a_shut_gate(tmp_path):
    text = make_report(tmp_path, nulls=False, ours={"zero_len_frac": 0.95})
    watch = text.split("## Watch")[1]
    assert "`ours`" in watch and "0.950" in watch
    assert "ensemble" not in watch and "base" not in watch


def test_report_watch_is_quiet_when_gates_are_open(tmp_path):
    text = make_report(tmp_path)
    watch = text.split("## Watch")[1]
    assert "no arm" in watch.lower()


def test_report_pools_over_all_checkpoints_not_only_the_last(tmp_path):
    text = make_report(tmp_path, steps=(10, 20))
    assert "18 checkpoint rows" in text


def test_report_refuses_when_a_run_is_missing(tmp_path):
    out_root = tmp_path / "runs"
    write_fake_runs(out_root)
    (out_root / "base" / "s2" / "metrics.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="base/s2"):
        pilot.write_report(out_root, CostLedger(tmp_path / "l.csv"), tmp_path / "pilot.md", 20)


def test_report_refuses_incomplete_runs(tmp_path):
    out_root = tmp_path / "runs"
    write_fake_runs(out_root)                       # checkpoints at steps 10 and 20
    p = out_root / "ensemble" / "s1" / "metrics.jsonl"
    p.write_text(p.read_text().splitlines()[0] + "\n")   # keep only the step-10 checkpoint
    out = tmp_path / "pilot.md"
    with pytest.raises(ValueError, match=r"ensemble/s1 \(last step 10, expected 20\)"):
        pilot.write_report(out_root, CostLedger(tmp_path / "l.csv"), out, 20)
    assert not out.exists()
    # the same data is complete for a pilot that stops at step 10 only if every run does: it does not
    with pytest.raises(ValueError, match="incomplete"):
        pilot.write_report(out_root, CostLedger(tmp_path / "l.csv"), out, 10)


def test_report_names_a_torn_metrics_line(tmp_path):
    out_root = tmp_path / "runs"
    write_fake_runs(out_root)
    p = out_root / "base" / "s0" / "metrics.jsonl"
    p.write_text(p.read_text() + '{"step": 3')
    with pytest.raises(ValueError, match="base/s0.*unparseable"):
        pilot.write_report(out_root, CostLedger(tmp_path / "l.csv"), tmp_path / "pilot.md", 20)


def test_report_constant_latent_error_makes_the_decision_statistic_unavailable(tmp_path):
    text = make_report(tmp_path, nulls=False, ours={"oracle_latent_err": 1.0},
                       ensemble={"oracle_latent_err": 1.0}, base={"oracle_latent_err": 1.0})
    assert "decision statistic unavailable" in text and "not finite" in text
    assert "diag_win = False" in text
    assert "**Verdict: MIXED**" in text


def test_report_refuses_a_run_with_a_null_final_score(tmp_path):
    out_root = tmp_path / "runs"
    write_fake_runs(out_root)
    p = out_root / "ours" / "s1" / "metrics.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    rows[-1]["score"] = None
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="ours/s1"):
        pilot.write_report(out_root, CostLedger(tmp_path / "l.csv"), tmp_path / "pilot.md", 20)


# --------------------------------------------------------------------------- launcher
class FakeLedger:
    def __init__(self, fail_on_call=None):
        self.calls, self.fail_on_call = [], fail_on_call

    def check_can_launch(self, est_hours, cfg, allow_reserve=False):
        self.calls.append((est_hours, cfg, allow_reserve))
        if self.fail_on_call == len(self.calls):
            raise BudgetExceeded("over budget")


def _write_final(out_dir: Path, cfg: Config = CFG, stamp="current") -> None:
    """A metrics file ending with the final checkpoint, stamped like `run_arm` stamps it (`stamp=None`: an old
    run with no `config_stamp`)."""
    stamp = run_stamp(cfg) if stamp == "current" else stamp
    extra = {} if stamp is None else {"config_stamp": stamp}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.jsonl").write_text(
        json.dumps({"step": cfg.agent_steps // 2, **extra}) + "\n" + json.dumps({"step": cfg.agent_steps, **extra}) + "\n")


@pytest.fixture
def fake_run_arm(monkeypatch):
    calls = []

    def fake(cfg, arm, task, dataset, seed, data_root, cache_root, out_dir, env_factory=None,
             expected_len=_AUTO, ledger=None):
        calls.append(dict(cfg=cfg, arm=arm, task=task, dataset=dataset, seed=seed, data_root=data_root,
                          cache_root=cache_root, out_dir=Path(out_dir), expected_len=expected_len,
                          ledger=ledger))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        _write_final(Path(out_dir), cfg)

    monkeypatch.setattr(pilot, "run_arm", fake)
    return calls


def launch(tmp_path, ledger, cfg=CFG, tiny=False, allow_reserve=False):
    return pilot.launch(cfg, tmp_path / "data", tmp_path / "cache", tmp_path / "out", ledger,
                        tiny=tiny, allow_reserve=allow_reserve)


def test_launch_order_paths_and_budget_check_per_run(tmp_path, fake_run_arm):
    ledger = FakeLedger()
    result = launch(tmp_path, ledger)
    order = [(c["arm"], c["seed"]) for c in fake_run_arm]
    assert order == [(a, s) for a in ("ours", "ensemble", "base") for s in range(3)]
    assert all(c["task"] == "cheetah_run" and c["dataset"] == "medium" for c in fake_run_arm)
    assert [c["out_dir"] for c in fake_run_arm] == [tmp_path / "out" / a / f"s{s}"
                                                    for a, s in order]
    assert all(c["ledger"] is ledger and c["expected_len"] is _AUTO and c["cfg"] is CFG
               for c in fake_run_arm)
    assert all(c["data_root"] == tmp_path / "data" and c["cache_root"] == tmp_path / "cache"
               for c in fake_run_arm)
    # one conservative check per run, with the per-run cap as the estimate
    assert len(ledger.calls) == 9
    assert all(h == CFG.max_gpu_hours_per_run and c is CFG and not r for h, c, r in ledger.calls)
    assert result.exit_code == 0 and result.skipped == [] and len(result.ran) == 9


def test_launch_tiny_and_allow_reserve_flags(tmp_path, fake_run_arm):
    ledger = FakeLedger()
    launch(tmp_path, ledger, tiny=True, allow_reserve=True)
    assert all(c["expected_len"] is None for c in fake_run_arm)
    assert all(r for _, _, r in ledger.calls)


def test_launch_stops_on_budget_exceeded_and_names_skipped_runs(tmp_path, fake_run_arm, capsys):
    ledger = FakeLedger(fail_on_call=5)   # the 5th run is ensemble/s1
    result = launch(tmp_path, ledger)
    assert [(c["arm"], c["seed"]) for c in fake_run_arm] == [("ours", 0), ("ours", 1), ("ours", 2),
                                                             ("ensemble", 0)]
    assert result.exit_code != 0
    assert result.skipped == [("ensemble", 1), ("ensemble", 2), ("base", 0), ("base", 1), ("base", 2)]
    out = capsys.readouterr().out
    assert "over budget" in out
    for name in ("ensemble/s1", "ensemble/s2", "base/s0", "base/s1", "base/s2"):
        assert name in out
    assert "ensemble/s0" not in out.split("skipped")[-1]


def test_launch_resumes_by_skipping_runs_with_a_final_checkpoint(tmp_path, fake_run_arm):
    done = tmp_path / "out" / "ours" / "s0"
    _write_final(done)
    partial = tmp_path / "out" / "ours" / "s1"
    partial.mkdir(parents=True)
    (partial / "metrics.jsonl").write_text(json.dumps({"step": 10}) + "\n")
    torn = tmp_path / "out" / "ours" / "s2"
    torn.mkdir(parents=True)
    (torn / "metrics.jsonl").write_text(json.dumps({"step": 10}) + "\n" + '{"step": 2')
    empty = tmp_path / "out" / "ensemble" / "s0"
    empty.mkdir(parents=True)
    (empty / "metrics.jsonl").write_text("")

    ledger = FakeLedger()
    result = launch(tmp_path, ledger)
    ran = [(c["arm"], c["seed"]) for c in fake_run_arm]
    assert ("ours", 0) not in ran
    assert ran[:3] == [("ours", 1), ("ours", 2), ("ensemble", 0)]   # partial, torn, empty are redone
    assert len(ran) == 8 and len(ledger.calls) == 8                 # no budget check for a skipped run
    assert result.exit_code == 0 and result.already_done == [("ours", 0)]


def test_launch_resume_does_not_treat_a_checkpoint_from_another_config_as_final(tmp_path, fake_run_arm):
    d = tmp_path / "out" / "ours" / "s0"
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text(json.dumps({"step": 10_000}) + "\n")   # step != agent_steps
    launch(tmp_path, FakeLedger())
    assert ("ours", 0) in [(c["arm"], c["seed"]) for c in fake_run_arm]


def test_launch_with_real_ledger_stops_when_budget_is_spent(tmp_path, fake_run_arm):
    cfg = replace(CFG, budget_usd=100.0, reserve_usd=0.0, gpu_usd_per_hour=1.0, max_gpu_hours_per_run=8.0)
    ledger = CostLedger(tmp_path / "ledger.csv")
    ledger.record("earlier", "phase1", 95.0, 1.0)      # 95 + 8 > 100
    result = launch(tmp_path, ledger, cfg=cfg)
    assert fake_run_arm == [] and result.exit_code != 0 and len(result.skipped) == 9


# --------------------------------------------------------------------------- run stamps (final review I3)
def test_run_stamp_of_reads_the_last_row_and_is_none_for_old_or_missing_files(tmp_path):
    _write_final(tmp_path / "a", stamp="S1")
    assert pilot.run_stamp_of(tmp_path / "a") == "S1"
    _write_final(tmp_path / "old", stamp=None)
    assert pilot.run_stamp_of(tmp_path / "old") is None
    assert pilot.run_stamp_of(tmp_path / "missing") is None
    (tmp_path / "torn").mkdir()
    (tmp_path / "torn" / "metrics.jsonl").write_text(json.dumps({"step": 1, "config_stamp": "S"}) + "\n" + '{"st')
    assert pilot.run_stamp_of(tmp_path / "torn") is None


@pytest.mark.parametrize("stamp", ["another-config", None])
def test_launch_refuses_when_a_complete_run_has_another_stamp_and_touches_nothing(tmp_path, fake_run_arm, capsys,
                                                                                  stamp):
    _write_final(tmp_path / "out" / "ours" / "s0")                          # fine
    stale = tmp_path / "out" / "ensemble" / "s1"
    _write_final(stale, stamp=stamp)
    before = sorted((p, p.read_bytes()) for p in (tmp_path / "out").rglob("*") if p.is_file())
    ledger = FakeLedger()
    result = launch(tmp_path, ledger)
    assert result.exit_code == 2 and result.stale == [("ensemble", 1)]
    assert fake_run_arm == [] and ledger.calls == [] and result.ran == [] and result.skipped == []
    assert sorted((p, p.read_bytes()) for p in (tmp_path / "out").rglob("*") if p.is_file()) == before
    out = capsys.readouterr().out
    assert "ensemble/s1" in out and "ours/s0" not in out and str(stale) in out


def test_launch_skips_complete_runs_with_the_current_stamp(tmp_path, fake_run_arm):
    _write_final(tmp_path / "out" / "ours" / "s0")
    result = launch(tmp_path, FakeLedger())
    assert result.exit_code == 0 and result.stale == [] and result.already_done == [("ours", 0)]
    assert ("ours", 0) not in [(c["arm"], c["seed"]) for c in fake_run_arm]


def test_launch_ignores_the_stamp_of_incomplete_runs(tmp_path, fake_run_arm):
    d = tmp_path / "out" / "ours" / "s0"
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text(json.dumps({"step": 10, "config_stamp": "another"}) + "\n")
    assert launch(tmp_path, FakeLedger()).exit_code == 0
    assert ("ours", 0) in [(c["arm"], c["seed"]) for c in fake_run_arm]


# --------------------------------------------------------------------------- CLI
def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "pilot.py"
    spec = importlib.util.spec_from_file_location("pilot_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cli_parses_both_subcommands():
    script = _load_script()
    ap = script.build_parser()
    a = ap.parse_args(["launch", "--data-root", "d", "--cache-root", "c", "--tiny", "--allow-reserve"])
    assert a.cmd == "launch" and a.tiny and a.allow_reserve
    assert a.out_root is None and a.ledger is None and a.data_root == Path("d") and a.cache_root == Path("c")
    b = ap.parse_args(["report", "--data-root", "d", "--cache-root", "c", "--ledger", "l.csv", "--tiny"])
    assert b.cmd == "report" and b.ledger == Path("l.csv") and b.tiny
    with pytest.raises(SystemExit):
        ap.parse_args(["report", "--data-root", "d", "--cache-root", "c", "--allow-reserve"])


def test_cli_report_end_to_end(tmp_path, capsys):
    script = _load_script()
    out_root = tmp_path / "runs"
    write_fake_runs(out_root)
    results = tmp_path / "results" / "pilot.md"
    code = script.main(["report", "--data-root", "d", "--cache-root", "c", "--out-root", str(out_root),
                        "--ledger", str(tmp_path / "ledger.csv"), "--results", str(results), "--tiny"])
    assert code == 0 and "**Verdict: CONTINUE**" in results.read_text()
    assert "Verdict: CONTINUE" in capsys.readouterr().out


def test_cli_launch_returns_nonzero_when_budget_stops_it(tmp_path, fake_run_arm, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(pilot.CostLedger, "check_can_launch",
                        lambda self, *a, **k: (_ for _ in ()).throw(BudgetExceeded("no money")))
    code = script.main(["launch", "--data-root", "d", "--cache-root", "c", "--tiny",
                        "--out-root", str(tmp_path / "o"), "--ledger", str(tmp_path / "l.csv")])
    assert code != 0 and fake_run_arm == []


def test_cli_launch_tiny_refuses_default_paths(tmp_path, fake_run_arm, capsys):
    script = _load_script()
    base = ["launch", "--data-root", "d", "--cache-root", "c", "--tiny"]
    for extra in ([], ["--out-root", str(tmp_path / "o")], ["--ledger", str(tmp_path / "l.csv")]):
        with pytest.raises(SystemExit) as e:
            script.main(base + extra)
        assert e.value.code != 0
        assert "explicit --out-root and --ledger" in capsys.readouterr().err
    assert fake_run_arm == []


def test_cli_report_prints_a_clean_error_and_exits_1(tmp_path, capsys):
    script = _load_script()
    out_root = tmp_path / "runs"
    write_fake_runs(out_root)
    (out_root / "base" / "s2" / "metrics.jsonl").unlink()
    results = tmp_path / "pilot.md"
    code = script.main(["report", "--data-root", "d", "--cache-root", "c", "--out-root", str(out_root),
                        "--ledger", str(tmp_path / "l.csv"), "--results", str(results), "--tiny"])
    err = capsys.readouterr().err
    assert code == 1 and err.startswith("error:") and "base/s2" in err and err.count("\n") == 1
    assert not results.exists()


# --------------------------------------------------------------------------- launch subsets (final review I1)
def test_launch_a_subset_runs_only_those_runs_in_the_canonical_order(tmp_path, fake_run_arm):
    ledger = FakeLedger()
    result = pilot.launch(CFG, tmp_path / "data", tmp_path / "cache", tmp_path / "out", ledger,
                          arms=("ours",), seeds=(0,))
    assert [(c["arm"], c["seed"]) for c in fake_run_arm] == [("ours", 0)] and len(ledger.calls) == 1
    assert result.ran == [("ours", 0)] and result.exit_code == 0
    fake_run_arm.clear()
    pilot.launch(CFG, tmp_path / "data", tmp_path / "cache", tmp_path / "out2", FakeLedger(),
                 arms=("base", "ensemble", "ours"), seeds=(2, 1))
    # `ensemble` reuses what `ours` cached, so ours always goes first whatever order is passed
    assert [(c["arm"], c["seed"]) for c in fake_run_arm] == [
        ("ours", 1), ("ours", 2), ("ensemble", 1), ("ensemble", 2), ("base", 1), ("base", 2)]


def test_launch_rejects_arms_and_seeds_outside_the_pilot(tmp_path, fake_run_arm):
    for kw in ({"arms": ("pixel",)}, {"seeds": (3,)}, {"arms": ()}, {"seeds": ()}):
        with pytest.raises(ValueError):
            pilot.launch(CFG, tmp_path / "d", tmp_path / "c", tmp_path / "o", FakeLedger(), **kw)
    assert fake_run_arm == []


def test_cli_launch_forwards_arms_and_seeds_and_defaults_to_the_full_pilot(tmp_path, fake_run_arm):
    script = _load_script()
    base = ["launch", "--data-root", "d", "--cache-root", "c", "--tiny",
            "--out-root", str(tmp_path / "o"), "--ledger", str(tmp_path / "l.csv")]
    assert script.main(base + ["--arms", "ours", "--seeds", "0"]) == 0
    assert [(c["arm"], c["seed"]) for c in fake_run_arm] == [("ours", 0)]
    fake_run_arm.clear()
    assert script.main(base) == 0  # ours/s0 is complete now, so the other 8 run, in the original order
    assert [(c["arm"], c["seed"]) for c in fake_run_arm] == [
        (a, s) for a in ("ours", "ensemble", "base") for s in (0, 1, 2)][1:]
    with pytest.raises(SystemExit):
        script.build_parser().parse_args(base + ["--arms", "pixel"])
    with pytest.raises(SystemExit):
        script.build_parser().parse_args(base + ["--seeds", "7"])
