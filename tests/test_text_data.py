"""Text mode: tokenized-corpus helpers, probe pool, text evaluation, and training on a synthetic corpus (no network)."""
import json
import math
import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.text import text_progress
from src.seq_data import SeqDataConfig, lm_losses, paired_batch, sample_tokens, sample_train_batch
from src.seq_model import SeqModelConfig, build_seq_model
from src.seq_train import load_seq_config, train_seq
from src.text_data import (doc_positions, encode_stories, load_text, probe_pool, sample_text_windows, story_starts,
                           text_eval_batch)

V, EOT = 300, 299


@pytest.fixture
def corpus(tmp_path):
    """Synthetic corpus: stories of 20-90 Zipf-distributed tokens, each followed by EOT."""
    rng = np.random.default_rng(0)
    def stream(n):
        out = []
        for _ in range(n):
            out += list(np.minimum(rng.zipf(1.3, rng.integers(20, 90)) - 1, V - 2)) + [EOT]
        return np.asarray(out, dtype=np.uint16)
    train, val = stream(400), stream(60)
    counts = np.bincount(train, minlength=V)
    pool = probe_pool(counts, top_exclude=5, min_count=3, exclude=[EOT])
    d = tmp_path / "corpus"
    d.mkdir()
    np.save(d / "train.npy", train)
    np.save(d / "val.npy", val)
    np.save(d / "counts.npy", counts)
    json.dump(dict(tokenizer="synthetic", vocab=V, eot=EOT, probe_tokens=pool), open(d / "meta.json", "w"))
    return str(d)


def tcfg(corpus, **kw):
    base = dict(vocab=V, seq_len=64, probe_len=32, period_min=4, period_max=12, distinct=True, text_dir=corpus,
                text_early_min=2, text_early_max=6, text_late_min=30, text_late_max=80)
    return SeqDataConfig(**{**base, **kw})


def gen(s=0):
    return torch.Generator().manual_seed(s)


def test_encode_stories_appends_eot_after_every_story():
    fake = lambda texts: [[ord(c) % 50 for c in t] for t in texts]
    arr = encode_stories(["ab", "c"], fake, eot=99)
    assert arr.dtype == np.uint16 and arr.tolist() == [97 % 50, 98 % 50, 99, 99 % 50, 99]
    with pytest.raises(AssertionError):
        encode_stories(["x"], lambda t: [[70000]], eot=1)


def test_probe_pool_drops_frequent_rare_and_excluded_tokens():
    counts = np.array([1000, 500, 50, 50, 2, 200, 0])
    assert probe_pool(counts, top_exclude=2, min_count=10) == [2, 3, 5]
    assert probe_pool(counts, top_exclude=0, min_count=10, exclude=[0]) == [1, 2, 3, 5]


def test_story_starts_and_doc_positions():
    arr = np.array([5, 6, EOT, 7, 8, 9, EOT, 3])
    assert story_starts(arr, EOT).tolist() == [0, 3, 7]
    t = torch.tensor([[5, 6, EOT, 7, 8, EOT, 3]])
    assert doc_positions(t, EOT).tolist() == [[0, 1, 2, 0, 1, 2, 0]]


def test_training_windows_are_reproducible_slices_of_the_stream(corpus):
    arr = load_text(corpus)["train"]
    a, b = sample_text_windows(arr, 8, 64, gen(3)), sample_text_windows(arr, 8, 64, gen(3))
    assert torch.equal(a, b) and a.shape == (8, 64) and a.dtype == torch.long
    g = gen(3)
    offs = torch.randint(0, len(arr) - 64 + 1, (8,), generator=g).tolist()
    assert all(a[k].tolist() == np.asarray(arr[o:o + 64]).astype(int).tolist() for k, o in enumerate(offs))
    assert torch.equal(sample_train_batch(tcfg(corpus), 8, gen(3)), a)


def test_text_eval_windows_start_at_story_starts(corpus):
    ev = text_eval_batch(tcfg(corpus), 6, gen(1))
    val = load_text(corpus)["val"]
    starts = set(story_starts(val, EOT).tolist())
    assert ev["tokens"].shape == (6, 64) and (ev["docpos"][:, 0] == 0).all()
    for row in ev["tokens"]:
        hits = [s for s in starts if s + 64 <= len(val) and np.asarray(val[s:s + 64]).astype(int).tolist() == row.tolist()]
        assert hits
    assert torch.equal(ev["tokens"], text_eval_batch(tcfg(corpus), 6, gen(1))["tokens"])


def test_probes_use_only_pool_tokens_and_have_probe_length(corpus):
    cfg = tcfg(corpus)
    pool = set(load_text(corpus)["pool"].tolist())
    tok, per = sample_tokens(cfg, 32, gen())
    assert tok.shape == (32, 32) and set(tok.unique().tolist()) <= pool
    for b in range(32):
        p = int(per[b])
        assert tok[b, :p].unique().numel() == p and torch.equal(tok[b, p:], tok[b, : 32 - p])
    pb = paired_batch(cfg, 4, gen())
    assert pb["tokens"].shape == (8, 32)


def test_chunked_lm_losses_match_unchunked():
    torch.manual_seed(0)
    lg, tok = torch.randn(5, 7, 11), torch.randint(0, 11, (5, 7))
    torch.testing.assert_close(lm_losses(lg, tok, max_elems=20), lm_losses(lg, tok))


def test_text_progress_reports_story_position_scores(corpus):
    cfg = tcfg(corpus)
    m = build_seq_model(SeqModelConfig(d_model=32, n_heads=4), V, 64)
    r = text_progress(m, text_eval_batch(cfg, 6, gen(1)), cfg, chunk=2)
    assert r["text_n_early"] > 0 and r["text_n_late"] > 0
    assert abs(r["text_loss"] - math.log(V)) < 0.5 and abs(r["text_icl"]) < 0.3     # untrained: no ICL
    assert len(r["text_loss_by_docpos"]) == len(r["text_docpos_edges"])


TINY = ["data.vocab=300", "data.seq_len=64", "data.probe_len=32", "data.period_min=4", "data.period_max=12",
        "data.distinct=true", "data.text_early_min=2", "data.text_early_max=6", "data.text_late_min=30",
        "data.text_late_max=80", "model.d_model=32", "model.n_heads=4", "train.batch_size=8", "train.eval_every=10",
        "train.eval_size=8", "train.text_eval_size=4", "train.ckpt_every=10", "train.ckpt_log_points=0",
        "train.ckpt_opt_every=20", "train.float64_loss=false", "train.device=cpu"]


def run(corpus, d, steps, *extra, resume=False):
    cfg = load_seq_config(None, TINY + [f"data.text_dir={corpus}", f"train.run_dir={d}", f"train.steps={steps}", *extra])
    return train_seq(cfg, resume=resume)


def test_text_training_run_logs_text_and_probe_measures(corpus, tmp_path):
    _, rows, s = run(corpus, tmp_path / "t", 30)
    for k in ("text_loss", "text_icl", "text_icl_window", "gap", "max_induction_l1plus", "prev_token_scores"):
        assert k in rows[-1]
    assert rows[-1]["text_loss"] < rows[0]["text_loss"]                    # it learns the unigram statistics
    assert "icl" in s["milestones"]


def test_text_training_resumes_exactly(corpus, tmp_path):
    run(corpus, tmp_path / "full", 40)
    run(corpus, tmp_path / "split", 20)
    run(corpus, tmp_path / "split", 40, resume=True)
    rd = lambda d: [{k: v for k, v in json.loads(l).items() if k != "elapsed_s"} for l in open(d / "metrics.jsonl")]
    a, b = rd(tmp_path / "full"), rd(tmp_path / "split")
    assert [r["step"] for r in a] == [r["step"] for r in b]
    for ra, rb in zip(a, b):
        assert ra["text_loss"] == pytest.approx(rb["text_loss"], rel=1e-6) and ra["gap"] == pytest.approx(rb["gap"], abs=1e-9)


def test_text_mode_checks_vocab_and_disallows_mixtures(corpus, tmp_path):
    with pytest.raises(AssertionError):
        run(corpus, tmp_path / "bad", 10, "data.vocab=301")
    with pytest.raises(AssertionError):
        tcfg(corpus, lookup_frac=0.5)
