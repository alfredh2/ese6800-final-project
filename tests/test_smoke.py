"""End-to-end smoke test of both experiment pipelines with tiny models, on CPU and without downloads (about a minute):
every step of modular_addition/run.py and induction_heads/run.py runs on miniature inputs, and both figures.py redraw
the report figures from the tracked report data. Checks that the code runs; reproduces no result.

  python -m pytest -q"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.seq_train import train_seq
from src.text_data import probe_pool


def script(path, *args):
    subprocess.run([sys.executable, os.path.join(ROOT, path), *map(str, args)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------- modular addition --
def test_modular_addition_pipeline(tmp_path, monkeypatch):
    train = load_module("ma_train", "modular_addition/train.py")
    analyze = load_module("ma_analyze", "modular_addition/analyze.py")
    from src.train import train as train_run
    monkeypatch.setattr(analyze, "dev", "cpu")
    monkeypatch.setattr(train, "key_frequencies", lambda model, p: [5, 8, 44, 50])   # an untrained teacher has no clean set

    def run(role, seed, name, steps, **kw):
        freq = kw.pop("freq_loss", None)
        cfg = train.build_config(role, seed, str(tmp_path / name), **kw)
        cfg.train.device, cfg.train.steps, cfg.train.eval_every = "cpu", steps, 10
        cfg.train.ckpt_log_points, cfg.train.ckpt_every = 2, 0
        if freq:
            train.add_frequency_loss(cfg, freq, 100.0)
        return train_run(cfg)[2]

    run("teacher", 0, "teacher", 30)
    teacher = str(tmp_path / "teacher")
    for name, kw in (("sup", dict(split_seed=0)), ("kd", dict(teacher_model=teacher)),
                     ("teacher_only", dict(teacher_model=teacher, teacher_temperature=16.0)),
                     ("key", dict(teacher_model=teacher, temperature=8.0, freq_loss="key")),
                     ("random", dict(teacher_model=teacher, temperature=8.0, freq_loss="random"))):
        s = run("student", 100, name, 20, **kw)
        assert s["horizon_steps"] == 20
    info = json.load(open(tmp_path / "random" / "run_info.json"))["config"]
    assert info["data"]["split_seed"] == 0 and info["train"]["freq_lambda"] > 0
    t = analyze.teacher_stats(teacher)
    assert 0 <= t["key_logit_energy_fraction"] <= 1 and t["key"]
    assert analyze.fig1(teacher, t["key"], n_random=2)["val_acc"]["intact"] >= 0
    assert analyze.convergence(str(tmp_path / "key"))[2] == 20
    assert set(analyze.benchmark(str(tmp_path / "key" / "freq_aux.pt"), reps=1, steps=2, warmup=1)) == {"kd_T8", "kd_T8_key"}


# ----------------------------------------------------------------------------------------------- induction heads --
GPT2_EOT, GPT2_VOCAB = 50256, 50257


def gpt2_stream(rng, n_docs, ids):
    out = []
    for _ in range(n_docs):
        doc = list(rng.choice(ids, rng.integers(20, 60)))
        k = int(rng.integers(4, 10))
        out += doc + doc[:k] + [GPT2_EOT]          # some repeated text, as in real documents
    return np.asarray(out, dtype=np.uint16)


def fake_corpus(d, rng, ids, n_train, n_val):
    os.makedirs(d)
    train, val = gpt2_stream(rng, n_train, ids), gpt2_stream(rng, n_val, ids)
    counts = np.bincount(train, minlength=GPT2_VOCAB)
    np.save(os.path.join(d, "train.npy"), train)
    np.save(os.path.join(d, "val.npy"), val)
    np.save(os.path.join(d, "counts.npy"), counts)
    json.dump(dict(tokenizer="gpt2", vocab=GPT2_VOCAB, eot=GPT2_EOT,
                   probe_tokens=probe_pool(counts, 5, 3, exclude=[GPT2_EOT])), open(os.path.join(d, "meta.json"), "w"))


TINY = dict(d_model=32, n_heads=2, seq_len=64, probe_len=32, batch_size=4, eval_size=4, text_eval_size=4)


def shrink(cfg, steps):
    cfg.model.d_model, cfg.model.n_heads = TINY["d_model"], TINY["n_heads"]
    cfg.data.seq_len, cfg.data.probe_len, cfg.data.period_min, cfg.data.period_max = 64, 32, 4, 12
    cfg.data.text_early_min, cfg.data.text_early_max, cfg.data.text_late_min, cfg.data.text_late_max = 2, 6, 30, 60
    cfg.train.steps, cfg.train.batch_size, cfg.train.eval_every = steps, 4, 10
    cfg.train.eval_size, cfg.train.text_eval_size, cfg.train.amp = 4, 4, False
    cfg.train.ckpt_every, cfg.train.ckpt_log_points, cfg.train.ckpt_opt_every = 10, 0, 10
    if cfg.train.priority_file:
        cfg.train.priority_until = 10
    return cfg


def test_induction_pipeline(tmp_path, monkeypatch):
    prep = load_module("ih_prep", "induction_heads/prep_data.py")
    train = load_module("ih_train", "induction_heads/train.py")
    score = load_module("ih_score", "induction_heads/score_passages.py")
    rng = np.random.default_rng(0)
    c = str(tmp_path / "corpora")
    fake_corpus(f"{c}/tinystories", rng, np.arange(200, 400), 300, 300)    # stand-ins for the downloaded corpora
    fake_corpus(f"{c}/web", rng, np.arange(300, 600), 300, 300)
    prep.build(f"{c}/mix", lambda: prep.mix(f"{c}/mix", [f"{c}/tinystories", f"{c}/web"]))
    prep.build(f"{c}/mix_small", lambda: prep.compact(f"{c}/mix_small", f"{c}/mix", 256))
    os.makedirs(f"{c}/heldout")
    for name in ("arxiv", "code"):
        np.save(f"{c}/heldout/{name}.npy", gpt2_stream(rng, 100, np.arange(100, 700)))

    teacher = str(tmp_path / "teacher")
    cfg = shrink(train.build_config("teacher", 0, teacher, corpus=f"{c}/mix_small"), 30)
    cfg.train.opt_state_steps = (10, 20)
    train_seq(cfg)
    assert len(score.find_circuit(teacher)) == 3
    scores = str(tmp_path / "passage_scores.npz")
    script("induction_heads/score_passages.py", "--teacher", teacher, "--n", 64, "--out", scores, "--device", "cpu")
    assert np.load(scores)["B"].shape == (64,)
    monkeypatch.setattr(score, "FORMATION_STEPS", [10, 20])
    monkeypatch.setattr(score, "FORMATION_FINAL", 30)
    att = str(tmp_path / "attribution.npz")
    score.score_formation(argparse.Namespace(teacher=teacher, seed=0, device="cpu", out=att), score.find_circuit(teacher))
    assert np.load(att)["B_all"].shape == (512,)

    students = []
    for name, kw in (("ce", {}), ("kd_schedule", dict(teacher_model=teacher, schedule=scores))):
        run = str(tmp_path / "students" / f"{name}_seed0")
        _, _, s = train_seq(shrink(train.build_config("student", 0, run, corpus=f"{c}/mix_small", **kw), 20))
        students.append(run)
    assert s["cost"]["priority_oneoff_flops"] > 0
    out = str(tmp_path / "heldout_eval.jsonl")
    script("induction_heads/evaluate.py", teacher, *students, "--heldout", f"{c}/heldout", "--out", out, "--device", "cpu")
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 3 * 4 and all(np.isfinite(r["loss"]) for r in rows)


# ------------------------------------------------------------------------------------------------------- figures --
@pytest.mark.parametrize("track", ["modular_addition", "induction_heads"])
def test_report_figures_from_tracked_data(tmp_path, track):
    script(f"{track}/figures.py", "--out", tmp_path)
    assert len([f for f in os.listdir(tmp_path) if f.endswith(".png")]) == {"modular_addition": 2, "induction_heads": 5}[track]
