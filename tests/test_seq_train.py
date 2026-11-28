import json
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.loading import checkpoint_steps
from src.analysis.seq_runs import final_gap, sweep_run
from src.seq_model import seq_forward_flops
from src.seq_train import load_seq_config, load_seq_model, train_seq

TINY = ["data.vocab=16", "data.seq_len=24", "data.period_min=4", "data.period_max=10", "data.distinct=true",
        "model.d_model=32", "model.n_heads=4", "train.steps=30", "train.batch_size=8", "train.eval_every=10",
        "train.eval_size=8", "train.ckpt_every=10", "train.ckpt_log_points=0", "train.device=cpu"]


def run(tmp_path, name, *extra):
    cfg = load_seq_config(None, TINY + [f"train.run_dir={tmp_path}/{name}", *extra])
    return train_seq(cfg)


def rows_of(path):
    return [json.loads(l) for l in open(os.path.join(path, "metrics.jsonl"))]


def test_config_overrides_and_types():
    cfg = load_seq_config(None, TINY + ["train.betas=[0.8, 0.9]"])
    assert cfg.data.vocab == 16 and cfg.data.distinct is True and cfg.train.betas == (0.8, 0.9)
    assert cfg.hash() == load_seq_config(None, TINY + ["train.betas=[0.8, 0.9]"]).hash()


def test_supervised_run_writes_metrics_checkpoints_and_summary(tmp_path):
    _, rows, summ = run(tmp_path, "ce")
    d = tmp_path / "ce"
    assert [r["step"] for r in rows] == [0, 10, 20, 30]
    assert checkpoint_steps(str(d)) == [0, 10, 20, 30]
    assert rows_of(d) == json.loads(json.dumps(rows))
    for k in ("gap", "icl_seen", "icl", "max_prev_token_l0", "max_induction_l1plus", "own_circuit", "train_flops"):
        assert k in rows[-1]
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in rows)
    m, _ = load_seq_model(str(d), 30)
    per_step = 3 * seq_forward_flops(m, 8)
    assert summ["cost"]["student_flops_per_step"] == per_step and rows[-1]["train_flops"] == 30 * per_step
    assert summ["cost"]["teacher_flops_per_step"] == 0 and summ["budget_steps"] == 30
    assert set(summ["milestones"]) >= {"prev_token", "induction_attn", "icl", "icl_seen", "icl_raw", "thresholds"}


def test_training_is_deterministic(tmp_path):
    run(tmp_path, "a")
    run(tmp_path, "b")
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("elapsed_s",)} for r in rs]
    assert strip(rows_of(tmp_path / "a")) == strip(rows_of(tmp_path / "b"))


def test_kd_with_alpha_zero_reproduces_the_supervised_run(tmp_path):
    """Same saved init, same data stream: with alpha = 0 the KD objective is plain CE, so the runs must match
    exactly. This is the paired-design guarantee (only the objective differs)."""
    run(tmp_path, "teacher", "model.d_model=64", "model.init_seed=7")
    init = f"{tmp_path}/init.pt"
    run(tmp_path, "ce", f"train.init_path={init}")
    run(tmp_path, "kd0", f"train.init_path={init}", "train.loss=kd", "train.kd_alpha=0.0",
        f"train.teacher_dir={tmp_path}/teacher")
    a, b = rows_of(tmp_path / "ce"), rows_of(tmp_path / "kd0")
    for ra, rb in zip(a, b):
        assert ra["loss"] == pytest.approx(rb["loss"], rel=1e-9, abs=1e-12) and ra["gap"] == pytest.approx(rb["gap"], abs=1e-12)


def test_kd_differs_from_supervised_and_accounts_for_the_live_teacher(tmp_path):
    run(tmp_path, "teacher", "model.d_model=64", "model.init_seed=7")
    init = f"{tmp_path}/init.pt"
    run(tmp_path, "ce", f"train.init_path={init}")
    _, _, s = run(tmp_path, "kd", f"train.init_path={init}", "train.loss=kd", "train.kd_temperature=4.0",
                  f"train.teacher_dir={tmp_path}/teacher")
    assert rows_of(tmp_path / "ce")[-1]["loss"] != rows_of(tmp_path / "kd")[-1]["loss"]
    t, _ = load_seq_model(str(tmp_path / "teacher"))
    assert s["cost"]["teacher_flops_per_step"] == seq_forward_flops(t, 8) and s["cost"]["teacher_oneoff_flops"] == 0
    assert s["cost"]["teacher_train_flops"] > 0


def test_finite_dataset_caches_teacher_logits_once(tmp_path):
    run(tmp_path, "teacher", "model.d_model=64", "model.init_seed=7")
    _, rows, s = run(tmp_path, "kdf", "train.n_train_sequences=40", "train.loss=kd", f"train.teacher_dir={tmp_path}/teacher")
    t, _ = load_seq_model(str(tmp_path / "teacher"))
    assert s["cost"]["teacher_oneoff_flops"] == seq_forward_flops(t, 40) and s["cost"]["teacher_flops_per_step"] == 0
    assert rows[-1]["train_flops"] == 30 * s["cost"]["student_flops_per_step"] + seq_forward_flops(t, 40)


def test_sweep_tracks_the_final_circuit_through_every_checkpoint(tmp_path):
    run(tmp_path, "ce")
    d = str(tmp_path / "ce")
    rows, ms = sweep_run(d, reference_gap=1.0)
    assert [r["step"] for r in rows] == [0, 10, 20, 30]
    assert all(r["circuit"] == ms["circuit"] for r in rows) and len(ms["circuit"]) == 2
    assert {"dependence", "prev_token_dependence", "reference_gap"} <= set(ms) and ms["reference_gap"] == 1.0
    assert os.path.exists(os.path.join(d, "progress.jsonl")) and os.path.exists(os.path.join(d, "milestones.json"))
    assert isinstance(final_gap(d), float)
