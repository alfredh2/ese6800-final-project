"""Resuming a sequence run must reproduce an uninterrupted run exactly (same batches, same metrics)."""
import json
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_train import fork_run, load_seq_config, resumable_step, run_seq_config, train_seq

TINY = ["data.vocab=16", "data.seq_len=24", "data.period_min=4", "data.period_max=10", "data.distinct=true",
        "data.lookup_frac=0.5", "data.lookup_mode=dense", "model.d_model=32", "model.n_heads=4", "train.batch_size=8",
        "train.eval_every=10", "train.eval_size=8", "train.ckpt_every=10", "train.ckpt_log_points=0",
        "train.ckpt_opt_every=20", "train.device=cpu"]
STRIP = ("elapsed_s",)


def rows_of(d):
    return [{k: v for k, v in json.loads(l).items() if k not in STRIP} for l in open(os.path.join(d, "metrics.jsonl"))]


def cfg(d, steps, *extra):
    return load_seq_config(None, TINY + [f"train.run_dir={d}", f"train.steps={steps}", *extra])


@pytest.mark.parametrize("extra", [(), ("train.n_train_sequences=40",), ("train.warmup_steps=25",),
                                   ("train.lr_decay=cosine", "train.decay_start=35")])   # decay starts after the split
def test_resumed_run_matches_an_uninterrupted_run(tmp_path, extra):
    train_seq(cfg(tmp_path / "full", 50, *extra))
    train_seq(cfg(tmp_path / "split", 30, *extra))
    assert resumable_step(str(tmp_path / "split")) == 30            # the last step is always resumable
    train_seq(cfg(tmp_path / "split", 50, *extra), resume=True)
    a, b = rows_of(tmp_path / "full"), rows_of(tmp_path / "split")
    assert [r["step"] for r in a] == [r["step"] for r in b]
    for ra, rb in zip(a, b):
        assert ra["loss"] == pytest.approx(rb["loss"], rel=1e-9) and ra["gap"] == pytest.approx(rb["gap"], abs=1e-12)
        assert ra["lr"] == pytest.approx(rb["lr"])
    info = json.load(open(tmp_path / "split" / "run_info.json"))
    assert [(r["from_step"], r["to_steps"]) for r in info["resumes"]] == [(30, 50)]


def test_resume_uses_the_latest_checkpoint_with_optimizer_state_and_drops_later_metrics(tmp_path):
    d = tmp_path / "r"
    train_seq(cfg(d, 50))
    for s in (30, 40, 50):                                            # pretend the run died after step 20
        for ext in (".pt", ".json"):
            os.remove(d / "checkpoints" / f"step_{s:07d}{ext}")
    assert resumable_step(str(d)) == 20
    train_seq(cfg(d, 60), resume=True)
    steps = [r["step"] for r in rows_of(d)]
    assert steps == sorted(set(steps)) and steps[-1] == 60            # no duplicated rows from the dead segment
    assert run_seq_config(str(d)).train.steps == 60


def test_resume_refuses_a_budget_that_is_not_larger(tmp_path):
    train_seq(cfg(tmp_path / "r", 20))
    with pytest.raises(AssertionError):
        train_seq(cfg(tmp_path / "r", 20), resume=True)


def test_resume_applies_a_changed_learning_rate_from_the_resume_step(tmp_path):
    train_seq(cfg(tmp_path / "base", 40))
    train_seq(cfg(tmp_path / "bump", 20))
    train_seq(cfg(tmp_path / "bump", 40, "train.lr=3e-3", "train.weight_decay=0.2"), resume=True)
    base, bump = rows_of(tmp_path / "base"), rows_of(tmp_path / "bump")
    assert all(r["lr"] == pytest.approx(1e-3) for r in bump if r["step"] <= 20)
    assert all(r["lr"] == pytest.approx(3e-3) for r in bump if r["step"] > 20)
    assert [r["loss"] for r in base if r["step"] <= 20] == [r["loss"] for r in bump if r["step"] <= 20]
    assert base[-1]["loss"] != bump[-1]["loss"]
    info = json.load(open(tmp_path / "bump" / "run_info.json"))
    assert info["resumes"][-1]["lr"] == 3e-3 and info["config"]["train"]["weight_decay"] == 0.2


def test_fork_branches_a_run_without_touching_the_source(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    train_seq(cfg(src, 40))
    before = rows_of(src)
    fork_run(str(src), str(dst), 20)
    train_seq(load_seq_config(None, TINY + [f"train.run_dir={dst}", "train.steps=40", "train.lr=3e-3"],
                              base=json.load(open(dst / "run_info.json"))["config"]), resume=True)
    assert rows_of(src) == before                                     # source untouched
    after = rows_of(dst)
    assert [r for r in after if r["step"] <= 20] == [r for r in before if r["step"] <= 20]
    assert after[-1]["step"] == 40 and after[-1]["loss"] != before[-1]["loss"]
    info = json.load(open(dst / "run_info.json"))
    assert info["forked_from"] == {"run": str(src), "step": 20}
    with pytest.raises(AssertionError):
        fork_run(str(src), str(tmp_path / "x"), 10)                   # step 10 has no optimizer state


@pytest.mark.parametrize("kind", ["cosine", "linear"])
def test_fork_with_decay_anneals_from_the_fork_step(tmp_path, kind):
    train_seq(cfg(tmp_path / "src", 40, "train.lr=0.01"))
    fork_run(str(tmp_path / "src"), str(tmp_path / "dec"), 20)
    _, rows, _ = train_seq(cfg(tmp_path / "dec", 60, "train.lr=0.01", f"train.lr_decay={kind}", "train.decay_start=20",
                               "train.min_lr_frac=0.1"), resume=True)
    lr = {r["step"]: r["lr"] for r in rows}
    assert lr[20] == pytest.approx(0.01) and lr[60] == pytest.approx(0.001)
    assert lr[40] == pytest.approx(0.0055)                     # halfway: cosine and linear agree at the midpoint
    assert all(lr[a] >= lr[b] for a, b in zip(range(20, 60, 10), range(30, 61, 10)))
