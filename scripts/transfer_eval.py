"""Generality of text students: evaluate checkpoints on held-out transfer corpora (scripts/tokenize_transfer.py) and on
the in-distribution validation streams, with the same fixed windows for every run.
Usage: python scripts/transfer_eval.py results/text/stu_ce results/text/stu_bsched ... --transfer results/text/transfer \
           [--every 1000] --out results/text/transfer_eval.jsonl
Sets: tinystories (the run's validation stream), web (val_web.npy of the corpus the vocabulary was compacted from,
if present), and every <set>.npy in
--transfer (GPT-2 ids, mapped onto the run's compact vocabulary; out-of-vocabulary tokens become UNK).
Per run, checkpoint and set (one jsonl row; rows already in --out are skipped, so the script resumes):
  loss            mean next-token loss on --windows random windows of seq_len tokens (end-of-text and UNK targets
                  excluded); unk_frac = share of targets that are UNK
  loss_ind1       ... on the targets the 1-token induction rule predicts (scripts/proxy_windows.py; no UNK or
                  end-of-text key/target), loss_other on the rest, ind1_frac their share: in-context copying on
                  natural text of that distribution
  icl             Olsson-style ICL score by window position: mean loss on the last 250 targets minus on targets 10-29
                  (negative = later tokens are easier)
  rep_*           repeated-segment probe on that corpus (src/analysis/text.py text_repeat_progress, segments of
                  probe_len // 2 tokens): rep_copy_gap, rep_ind_gap (induction gain), rep_max_ind_l1plus, rep_max_prev_l0
Checkpoints: the last one, plus every --every steps (0 = the last only)."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from proxy_windows import ind1_hits
from src.analysis.loading import checkpoint_steps
from src.analysis.text import text_repeat_progress
from src.seq_data import lm_losses
from src.seq_train import load_seq_model, run_seq_config
from src.text_data import load_text, remap_tokens, repeat_segments, sample_text_windows

GPT2_EOT = 50256


def corpus_sets(cfg, transfer_dir):
    T = load_text(cfg.data.text_dir)
    sets = {"tinystories": np.asarray(T["val"])}
    web = os.path.join(T["meta"].get("compacted_from", ""), "val_web.npy")   # GPT-2 ids of the uncompacted mix
    if os.path.exists(web):
        sets["web"] = remap_tokens(np.load(web), T["meta"], GPT2_EOT)
    for f in sorted(glob.glob(os.path.join(transfer_dir, "*.npy"))):
        sets[os.path.basename(f)[:-4]] = remap_tokens(np.load(f), T["meta"], GPT2_EOT)
    return sets, T["meta"]


@torch.no_grad()
def evaluate(model, win, rep, eot, unk, chunk=16):
    tok = win
    losses = torch.cat([lm_losses(model(tok[i:i + chunk]), tok[i:i + chunk]) for i in range(0, len(tok), chunk)]).cpu()
    t = tok.cpu()
    tgt, key = t[:, 1:], t[:, :-1]
    ok = (tgt != eot) & (tgt != unk)
    hit = torch.from_numpy(ind1_hits(t.numpy(), eot)) & ok & (key != unk)
    L = t.shape[1]
    pos = torch.arange(1, L)[None].expand_as(tgt)
    early, late = ok & (pos >= 10) & (pos < 30), ok & (pos >= L - 250)
    mean = lambda m: float(losses[m].mean()) if m.any() else float("nan")
    r = dict(loss=mean(ok), unk_frac=float((tgt == unk).float().mean()), loss_ind1=mean(hit), loss_other=mean(ok & ~hit),
             ind1_frac=float(hit.sum() / ok.sum()), icl=mean(late) - mean(early))
    p = text_repeat_progress(model, rep)
    r.update(rep_copy_gap=p["text_rep_copy_gap"], rep_ind_gap=p["text_rep_ind_gap"],
             rep_max_ind_l1plus=p["text_rep_max_ind_l1plus"], rep_max_prev_l0=p["text_rep_max_prev_l0"])
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--transfer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--max-step", type=int, default=0, help="ignore checkpoints after this step (0 = none)")
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--rep-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {(r["run"], r["step"], r["set"]) for r in map(json.loads, open(a.out))}
    batches = {}   # (text_dir, seq_len, probe_len) -> {set: (windows, repeat batch)}: identical for every run
    with open(a.out, "a") as f:
        for run in a.runs:
            cfg = run_seq_config(run)
            bkey = (cfg.data.text_dir, cfg.data.seq_len, cfg.data.probe_len)
            if bkey not in batches:
                sets, meta = corpus_sets(cfg, a.transfer)
                batches[bkey] = {}
                for i, (name, arr) in enumerate(sets.items()):
                    g = torch.Generator().manual_seed(a.seed + i)
                    batches[bkey][name] = (sample_text_windows(arr, a.windows, cfg.data.seq_len, g),
                                           repeat_segments(arr, meta["eot"], a.rep_n, cfg.data.probe_len // 2, g),
                                           meta["eot"], meta["unk"])
            steps = [s for s in checkpoint_steps(run) if not a.max_step or s <= a.max_step]
            pick = sorted({steps[-1]} | ({s for s in steps if s % a.every == 0} if a.every else set()))
            for s in pick:
                todo = [n for n in batches[bkey] if (run, s, n) not in done]
                if not todo:
                    continue
                m, _ = load_seq_model(run, s, device=a.device)
                m.eval()
                for n in todo:
                    win, rep, eot, unk = batches[bkey][n]
                    rep = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in rep.items()}
                    r = dict(run=run, step=s, set=n, **evaluate(m, win.to(a.device), rep, eot, unk))
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                print(f"{run} step {s}: {', '.join(todo)}", flush=True)
    print("wrote", a.out)
