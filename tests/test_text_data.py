"""Text mode: tokenized-corpus helpers, probe pool, text evaluation, and training on a synthetic corpus (no network)."""
import json
import math
import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.text import text_progress, text_repeat_progress
from src.seq_data import SeqDataConfig, lm_losses, paired_batch, sample_tokens, sample_train_batch
from src.seq_model import SeqModelConfig, build_seq_model
from src.seq_train import load_seq_config, train_seq
from src.text_data import (compact_vocab, doc_positions, encode_stories, load_text, probe_pool, remap_tokens,
                           sample_text_windows,
                           story_starts, text_eval_batch, text_repeat_batch)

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
    assert probe_pool(counts, top_exclude=1, min_count=10, max_rank=3) == [1, 5]      # ranks 1-2 of 0,1,5,2,3,...


def test_compact_vocab_keeps_the_most_frequent_tokens_in_rank_order():
    counts = np.array([5, 100, 0, 40, 7, 1000, 60])           # eot = 5 (most frequent; never kept as ordinary)
    table, kept = compact_vocab(counts, vocab=5, eot=5)
    assert kept.tolist() == [1, 6, 3]                        # ids 0, 1, 2 in frequency order
    assert table.tolist() == [3, 0, 3, 2, 3, 4, 1]           # UNK = 3, eot -> 4
    assert table.dtype == np.uint16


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


def test_compact_vocab_script_remaps_a_corpus_that_trains(corpus, tmp_path):
    import subprocess
    out = tmp_path / "small"
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "compact_vocab.py")
    subprocess.run([sys.executable, script, "--src", corpus, "--out", str(out), "--vocab", "64", "--top-exclude", "2",
                    "--max-rank", "40", "--min-count", "1"], check=True, capture_output=True)
    meta = json.load(open(out / "meta.json"))
    old, new = np.load(os.path.join(corpus, "train.npy")), np.load(out / "train.npy")
    assert meta["vocab"] == 64 and meta["eot"] == 63 and meta["unk"] == 62 and len(new) == len(old)
    kept = np.array(meta["kept"])
    known = new < 62
    assert (kept[new[known]] == old[known]).all() and ((new == 63) == (old == EOT)).all()
    assert set(meta["probe_tokens"]) <= set(range(2, 40)) and 62 not in meta["probe_tokens"]
    cfg = load_seq_config(None, TINY + [f"data.text_dir={out}", "data.vocab=64", f"train.run_dir={tmp_path / 'r'}",
                                        "train.steps=20", "model.layer_norm=true", "train.amp=true"])
    _, rows, _ = train_seq(cfg)
    assert rows[-1]["text_loss"] < rows[0]["text_loss"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed precision needs CUDA")
def test_amp_training_learns_and_resumes_exactly(corpus, tmp_path):
    extra = ("train.device=cuda", "train.amp=true", "model.layer_norm=true")
    run(corpus, tmp_path / "full", 40, *extra)
    run(corpus, tmp_path / "split", 20, *extra)
    run(corpus, tmp_path / "split", 40, *extra, resume=True)
    ck = torch.load(tmp_path / "full" / "checkpoints" / "step_0000040.pt", map_location="cpu")
    assert "scaler" in ck
    rd = lambda d: [json.loads(l) for l in open(d / "metrics.jsonl")]
    a, b = rd(tmp_path / "full"), rd(tmp_path / "split")
    assert a[-1]["text_loss"] < a[0]["text_loss"]
    for ra, rb in zip(a, b):
        assert ra["text_loss"] == pytest.approx(rb["text_loss"], rel=1e-4)


def test_repeat_batch_shows_the_same_segment_after_fresh_shuffled_and_exact_contexts(corpus):
    cfg = tcfg(corpus)
    b = text_repeat_batch(cfg, 10, gen(2))
    t, n, P = b["tokens"], b["n"], b["seg_len"]
    assert P == 16 and t.shape == (30, 33) and (t[:, 0] == EOT).all()
    fresh, shuf, rep = t[:n], t[n:2 * n], t[2 * n:]
    B = rep[:, P + 1:]
    assert torch.equal(fresh[:, P + 1:], B) and torch.equal(shuf[:, P + 1:], B) and torch.equal(rep[:, 1:P + 1], B)
    assert (torch.sort(shuf[:, 1:P + 1]).values == torch.sort(B).values).all()       # same tokens, new order
    assert not (fresh[:, 1:P + 1] == B).all(1).any()
    assert not (t[:, 1:] == EOT).any()                                                # segments lie inside stories
    assert torch.equal(t, text_repeat_batch(cfg, 10, gen(2))["tokens"])


def planted_corpus(tmp_path):
    """Stories over tokens 0..6 (end-of-text = 7) for the planted 8-token induction model of test_induction."""
    rng = np.random.default_rng(1)
    arr = np.concatenate([np.append(rng.integers(0, 7, 30), 7) for _ in range(200)]).astype(np.uint16)
    d = tmp_path / "planted"
    d.mkdir()
    for split in ("train", "val"):
        np.save(d / f"{split}.npy", arr)
    np.save(d / "counts.npy", np.bincount(arr, minlength=8))
    json.dump(dict(tokenizer="synthetic", vocab=8, eot=7, probe_tokens=list(range(7))), open(d / "meta.json", "w"))
    return str(d)


def test_repeat_probe_credits_a_planted_induction_circuit_and_not_a_count_copier(tmp_path):
    from tests.test_induction import planted_model
    cfg = SeqDataConfig(vocab=8, seq_len=12, probe_len=10, period_min=2, period_max=4, text_dir=planted_corpus(tmp_path))
    b = text_repeat_batch(cfg, 64, gen(0))
    m = planted_model()
    r = text_repeat_progress(m, b)
    assert r["text_rep_ind_gap"] > 1 and r["text_rep_loss_repeat"] < r["text_rep_loss_shuffled"]
    assert r["text_rep_prev_scores"][0][0] > 0.9 and r["text_rep_max_prev_l0"] > 0.9
    assert r["text_rep_ind_scores"][1][0] > 0.4 and r["text_rep_ind_scores"][1][1] < 0.2
    with torch.no_grad():
        m.blocks[0].W_O[0].zero_()          # no previous-token head: L1H0 copies every earlier token uniformly
    c = text_repeat_progress(m, b)
    assert abs(c["text_rep_ind_gap"]) < 1e-4          # order-blind copying earns no induction credit
    assert c["text_rep_copy_gap"] != 0


def test_text_runs_log_the_repeat_probe(corpus, tmp_path):
    _, rows, _ = run(corpus, tmp_path / "rp", 10)
    for k in ("text_rep_ind_gap", "text_rep_copy_gap", "text_rep_max_ind_l1plus", "text_rep_ind_scores"):
        assert k in rows[-1]
    _, rows, _ = run(corpus, tmp_path / "off", 10, "train.text_rep_size=0")
    assert "text_rep_ind_gap" not in rows[-1]


def test_mix_text_concatenates_corpora_and_keeps_the_chosen_validation(corpus, tmp_path):
    import subprocess
    other = tmp_path / "other"
    other.mkdir()
    rng = np.random.default_rng(7)
    arr = np.concatenate([np.append(rng.integers(0, 50, 40), EOT) for _ in range(30)]).astype(np.uint16)
    np.save(other / "train.npy", arr)
    np.save(other / "val.npy", arr[:200])
    json.dump(dict(tokenizer="synthetic", vocab=V, eot=EOT, probe_tokens=[]), open(other / "meta.json", "w"))
    out = tmp_path / "mix"
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "mix_text.py")
    subprocess.run([sys.executable, script, "--out", str(out), "--dirs", corpus, str(other), "--max-tokens", "0", "300"],
                   check=True, capture_output=True)
    a, m = np.load(os.path.join(corpus, "train.npy")), np.load(out / "train.npy")
    assert np.array_equal(m[:len(a)], a)
    tail = m[len(a):]
    assert len(tail) <= 300 and tail[-1] == EOT and np.array_equal(tail, arr[:len(tail)])      # cut at a story end
    assert np.array_equal(np.load(out / "val.npy"), np.load(os.path.join(corpus, "val.npy")))
    assert (out / "val_other.npy").exists()
    meta = json.load(open(out / "meta.json"))
    assert abs(sum(meta["token_shares"].values()) - 1) < 1e-9 and meta["n_train_tokens"] == len(m)


def test_remap_tokens_matches_compact_vocab():
    counts = np.array([5, 100, 0, 40, 7, 1000, 60])
    table, kept = compact_vocab(counts, vocab=5, eot=5)
    meta = dict(kept=kept.tolist(), unk=3, eot=4)
    arr = np.array([0, 1, 2, 3, 4, 5, 6, 1], dtype=np.uint16)
    assert remap_tokens(arr, meta, src_eot=5).tolist() == table[arr].tolist()


def priority_file(corpus, tmp_path, n=40, seed=0, name="prio.npz"):
    arr = load_text(corpus)["train"]
    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, len(arr) - 64 + 1, n)
    path = tmp_path / name
    np.savez(path, offsets=offsets, B=np.arange(n, dtype=np.float32), loss=np.zeros(n, np.float32), flops=123.0)
    return str(path), offsets


def test_priority_schedule_stops_on_a_metric_or_cap_and_charges_its_flops(corpus, tmp_path):
    pf, _ = priority_file(corpus, tmp_path)
    _, rows, s = run(corpus, tmp_path / "m", 40, f"train.priority_file={pf}", "train.priority_stop_metric=step",
                     "train.priority_stop_value=20")
    act = {r["step"]: r["priority_active"] for r in rows}
    assert act[10] and not act[20] and not act[40] and s["cost"]["priority_end_step"] == 20
    assert s["cost"]["priority_oneoff_flops"] == 123.0 and rows[0]["train_flops"] == 123.0
    _, rows, s = run(corpus, tmp_path / "c", 40, f"train.priority_file={pf}", "train.priority_until=30")
    assert [r["priority_active"] for r in rows if r["step"] in (20, 30)] == [True, False]


def test_priority_schedule_changes_training_only_while_active_and_resumes_exactly(corpus, tmp_path):
    pf, _ = priority_file(corpus, tmp_path)
    base = run(corpus, tmp_path / "base", 30)[1]
    off = run(corpus, tmp_path / "off", 30, f"train.priority_file={pf}", "train.priority_frac=0")[1]
    assert [r["text_loss"] for r in base] == [r["text_loss"] for r in off]          # frac 0: identical run
    on = run(corpus, tmp_path / "on", 30, f"train.priority_file={pf}", "train.priority_frac=1.0")[1]
    assert on[-1]["text_loss"] != base[-1]["text_loss"]
    extra = (f"train.priority_file={pf}", "train.priority_stop_metric=step", "train.priority_stop_value=30")
    run(corpus, tmp_path / "full", 40, *extra)
    run(corpus, tmp_path / "split", 20, *extra)
    run(corpus, tmp_path / "split", 40, *extra, resume=True)
    rd = lambda d: [json.loads(l) for l in open(d / "metrics.jsonl")]
    for ra, rb in zip(rd(tmp_path / "full"), rd(tmp_path / "split")):
        assert ra["text_loss"] == pytest.approx(rb["text_loss"], rel=1e-6) and ra["priority_active"] == rb["priority_active"]


def test_priority_windows_come_from_the_top_of_the_pool(corpus, tmp_path, monkeypatch):
    import src.seq_train as st
    pf, offsets = priority_file(corpus, tmp_path)
    seen = []
    real = st._flat
    monkeypatch.setattr(st, "_flat", lambda logits, x: (seen.append(x.detach().cpu().clone()), real(logits, x))[1])
    run(corpus, tmp_path / "spy", 5, f"train.priority_file={pf}", "train.priority_top=0.25", "train.priority_frac=0.5")
    arr = load_text(corpus)["train"]
    top = {tuple(np.asarray(arr[o:o + 64]).astype(int).tolist()) for o in offsets[np.arange(40) >= 30]}
    for x in seen:
        assert all(tuple(row.tolist()) in top for row in x[:4])                     # 0.5 * batch 8


def test_two_phase_schedule_switches_pools_and_resumes_exactly(corpus, tmp_path, monkeypatch):
    import src.seq_train as st
    p1, off1 = priority_file(corpus, tmp_path, seed=0, name="p1.npz")
    p2, off2 = priority_file(corpus, tmp_path, seed=1, name="p2.npz")
    seen = []
    real = st._flat
    monkeypatch.setattr(st, "_flat", lambda logits, x: (seen.append(x.detach().cpu().clone()), real(logits, x))[1])
    two = (f"train.priority_file={p1}", f"train.priority_file2={p2}", "train.priority_switch_until=10",
           "train.priority_top=0.25", "train.priority_frac=0.5")
    _, rows, s = run(corpus, tmp_path / "spy", 20, *two)
    assert {r["step"]: r["priority_phase"] for r in rows if r["step"] in (0, 10, 20)} == {0: 1, 10: 2, 20: 2}
    assert s["cost"]["priority_switch_step"] == 10 and s["cost"]["priority_oneoff_flops"] == 246.0
    arr = load_text(corpus)["train"]
    top = lambda off: {tuple(np.asarray(arr[o:o + 64]).astype(int).tolist()) for o in off[np.arange(40) >= 30]}
    t1, t2 = top(off1), top(off2)
    assert len(seen) == 20
    assert all(tuple(row.tolist()) in t1 for x in seen[:10] for row in x[:4])
    assert all(tuple(row.tolist()) in t2 for x in seen[10:] for row in x[:4])
    monkeypatch.setattr(st, "_flat", real)
    run(corpus, tmp_path / "full", 30, *two)
    run(corpus, tmp_path / "split", 20, *two)
    run(corpus, tmp_path / "split", 30, *two, resume=True)
    rd = lambda d: [json.loads(l) for l in open(d / "metrics.jsonl")]
    for ra, rb in zip(rd(tmp_path / "full"), rd(tmp_path / "split")):
        assert ra["text_loss"] == pytest.approx(rb["text_loss"], rel=1e-6) and ra["priority_phase"] == rb["priority_phase"]


ONLINE = ("train.priority_online=behavior", "train.online_every=10", "train.online_candidates=16", "train.online_rep_size=4")


def test_online_schedule_charges_its_flops_logs_m_and_stops(corpus, tmp_path):
    base = run(corpus, tmp_path / "base", 30)[1]
    off = run(corpus, tmp_path / "off", 30, *ONLINE, "train.priority_frac=0")[1]
    assert [r["text_loss"] for r in base] == [r["text_loss"] for r in off]          # frac 0: identical run
    _, rows, s = run(corpus, tmp_path / "on", 40, *ONLINE, "train.priority_stop_metric=step",
                     "train.priority_stop_value=20")
    act = {r["step"]: r["priority_active"] for r in rows}
    assert act[10] and not act[20] and s["cost"]["priority_end_step"] == 20 and s["cost"]["priority_pool"] == 2
    extra = {r["step"]: r["train_flops"] - rb["train_flops"] for r, rb in zip(rows, base)}
    assert extra[0] == 0 and extra[10] > 0 and extra[20] > extra[10] and extra[30] == extra[20]   # 2 refreshes
    assert isinstance(rows[-1]["online_M"], float) and rows[-1]["text_loss"] != base[-1]["text_loss"]


def test_online_schedule_resumes_exactly(corpus, tmp_path):
    extra = (*ONLINE, "train.priority_stop_metric=step", "train.priority_stop_value=30")
    run(corpus, tmp_path / "full", 40, *extra)
    run(corpus, tmp_path / "split", 20, *extra)
    run(corpus, tmp_path / "split", 40, *extra, resume=True)
    rd = lambda d: [json.loads(l) for l in open(d / "metrics.jsonl")]
    for ra, rb in zip(rd(tmp_path / "full"), rd(tmp_path / "split")):
        assert ra["text_loss"] == pytest.approx(rb["text_loss"], rel=1e-6) and ra["priority_active"] == rb["priority_active"]
        assert ra["train_flops"] == pytest.approx(rb["train_flops"]) and ra["online_M"] == pytest.approx(rb["online_M"])


def test_online_pool_is_the_top_of_the_candidates_by_formation_score(corpus, tmp_path, monkeypatch):
    import src.analysis.attribution as at
    import src.seq_train as st
    # fake formation scores: a window's score is its first token, so the pool must hold the highest-first-token windows
    monkeypatch.setattr(at, "formation_scores", lambda m, tok, d, chunk=4, amp=False: tok[:, :1].float().expand(-1, tok.shape[1] - 1))
    real_refresh_cands = []
    real_randint = torch.randint
    def spy_randint(*a, **k):
        out = real_randint(*a, **k)
        if a and a[-1] == (16,):
            real_refresh_cands.append(out.numpy().copy())
        return out
    monkeypatch.setattr(torch, "randint", spy_randint)
    seen = []
    real = st._flat
    monkeypatch.setattr(st, "_flat", lambda logits, x: (seen.append(x.detach().cpu().clone()), real(logits, x))[1])
    run(corpus, tmp_path / "spy", 5, *ONLINE, "train.priority_top=0.25", "train.priority_frac=0.5")
    arr = load_text(corpus)["train"]
    cand = real_refresh_cands[0]
    first = np.asarray([arr[o] for o in cand]).astype(int)
    top = {tuple(np.asarray(arr[o:o + 64]).astype(int).tolist()) for o in cand[np.argsort(-first, kind="stable")[:4]]}
    for x in seen:
        assert all(tuple(row.tolist()) in top for row in x[:4])                     # 0.5 * batch 8, pool 0.25 * 16
