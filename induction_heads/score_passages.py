"""Score text passages (512-token windows) with the trained teacher's induction circuit.

  python induction_heads/score_passages.py --teacher results/induction_heads/teacher \
      --out results/induction_heads/passage_scores.npz
  python induction_heads/score_passages.py --teacher results/induction_heads/teacher --formation \
      --out results/induction_heads/attribution.npz

Default: circuit importance of --n random training passages, the input of train.py --schedule. Circuit importance =
increase of the teacher's mean loss on the passage when its induction heads are mean-ablated (end-of-text targets
excluded; the means come from 256 other passages). Cost: two teacher forwards per passage, saved as `flops` and charged
to the scheduled students. The teacher runs in fp16 autocast, as it was trained.

--formation: report Fig. 3. On 256 TinyStories and 256 web validation passages, per token: circuit importance in the
teacher at step 20,000 and formation importance at each of the teacher's checkpoints 1,000-3,000, where the circuit
forms. Formation importance is TracIn-style: -grad(loss) . P grad(M), how much a passage's gradient step would move a
progress measure M (each circuit head's previous-token or prefix-matching score, and the induction gain on repeated
text), with P Adam's preconditioner from the teacher's saved optimizer state.

The circuit is read from the teacher's logged attention scores at its final step: the layer-0 head with the highest
previous-token score and the two layer-1 heads with the highest prefix-matching scores (L0H7, L1H6 and L1H0 for our
teacher). Circuit importance ablates the two layer-1 heads (default) or, with --formation, all three."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from src.analysis.attribution import (_token_ce, adam_preconditioner, formation_direction, formation_scores,
                                      reference_means, usage_scores)
from src.analysis.progress import head_ablation_hook
from src.seq_model import seq_forward_flops
from src.seq_train import load_seq_model, run_seq_config
from src.text_data import load_text, remap_tokens, story_starts, text_repeat_batch, windows

GPT2_EOT = 50256
FORMATION_STEPS = [1000, 1500, 2000, 2500, 3000]
FORMATION_FINAL = 20000   # teacher checkpoint for circuit importance in Fig. 3


def find_circuit(teacher_dir):
    """[(0, prev-token head), (1, best induction head), (1, second induction head)] from the last logged evaluation."""
    last = [json.loads(l) for l in open(os.path.join(teacher_dir, "metrics.jsonl"))][-1]
    prev, ind = np.array(last["prev_token_scores"][0]), np.array(last["induction_scores"][1])
    return [(0, int(prev.argmax()))] + [(1, int(h)) for h in np.argsort(-ind, kind="stable")[:2]]


def score_training_passages(a, circuit):
    t_start = time.time()
    m, cfg = load_seq_model(a.teacher, device=a.device)
    T = load_text(cfg.data.text_dir)
    arr, eot, L = T["train"], T["meta"]["eot"], cfg.data.seq_len
    rng = np.random.default_rng(a.seed)
    amp = a.device == "cuda"
    ref = windows(arr, rng.integers(0, len(arr) - L + 1, 256).tolist(), L).to(a.device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        means = reference_means(m, ref)
    hook = head_ablation_hook(circuit, "mean", means)
    offsets = rng.integers(0, len(arr) - L + 1, a.n)
    B = np.empty(a.n, np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for i in range(0, a.n, 32):
            x = windows(arr, offsets[i:i + 32].tolist(), L).to(a.device)
            ok = (x[:, 1:] != eot).float()
            B[i:i + 32] = ((((_token_ce(m(x, z_hook=hook), x) - _token_ce(m(x), x)) * ok).sum(1)
                            / ok.sum(1).clamp_min(1)).cpu().numpy())
            if (i // 32) % 500 == 0:
                print(f"{i + len(x)}/{a.n} passages, {time.time() - t_start:.0f} s", flush=True)
    flops = 2.0 * seq_forward_flops(m, a.n)
    np.savez(a.out, offsets=offsets, B=B, flops=flops, seconds=time.time() - t_start,
             circuit=np.array([f"{l}.{h}" for l, h in circuit]))
    print(f"circuit importance: mean {B.mean():.3f} nats, top-10% threshold {np.quantile(B, 0.9):.3f}; {flops:.3e} FLOPs")


def validation_passages(arr, eot, n, L, seed):
    starts = story_starts(arr, eot)
    starts = starts[starts <= len(arr) - L]
    return windows(arr, np.sort(np.random.default_rng(seed).choice(starts, size=n, replace=False)).tolist(), L)


def score_formation(a, circuit):
    cfg = run_seq_config(a.teacher)
    T = load_text(cfg.data.text_dir)
    meta, eot, L = T["meta"], T["meta"]["eot"], cfg.data.seq_len
    web = remap_tokens(np.load(os.path.join(meta["compacted_from"], "val_web.npy")), meta, GPT2_EOT)
    tok = torch.cat([validation_passages(T["val"], eot, 256, L, a.seed),
                     validation_passages(web, eot, 256, L, a.seed + 1)]).to(a.device)
    out = dict(corpus=np.repeat([0, 1], 256), target_eot=(tok[:, 1:] == eot).cpu().numpy())
    m, _ = load_seq_model(a.teacher, FORMATION_FINAL, device=a.device)
    means = reference_means(m, tok)
    out["B_all"] = usage_scores(m, tok, circuit, means=means).cpu().numpy()
    out["B_l1"] = usage_scores(m, tok, [c for c in circuit if c[0] >= 1], means=means).cpu().numpy()

    rep = text_repeat_batch(cfg.data, 32, torch.Generator().manual_seed(cfg.train.eval_seed + 3), a.device)
    measures = [("prev", c) for c in circuit if c[0] == 0] + [("ind", c) for c in circuit if c[0] >= 1] + [("behavior", None)]
    lr = {r["step"]: r["lr"] for r in map(json.loads, open(os.path.join(a.teacher, "metrics.jsonl")))}
    info = dict(teacher=a.teacher, final=FORMATION_FINAL, steps=FORMATION_STEPS, circuit=[f"{l}.{h}" for l, h in circuit],
                lr={s: lr.get(s) for s in FORMATION_STEPS})
    for s in FORMATION_STEPS:
        m, _ = load_seq_model(a.teacher, s, device=a.device)
        ck = torch.load(os.path.join(a.teacher, "checkpoints", f"step_{s:07d}.pt"), map_location=a.device)
        assert "optimizer" in ck, f"no optimizer state at step {s}: train the teacher with induction_heads/train.py"
        P = adam_preconditioner(m, ck["optimizer"])
        for kind, head in measures:
            name = kind if head is None else f"{kind}{head[0]}.{head[1]}"
            d, _ = formation_direction(m, rep, kind, head, P)
            A = formation_scores(m, tok, d).cpu().numpy()
            ok = ~out["target_eot"]
            out[f"A_{name}_{s}"] = np.array([A[i][ok[i]].mean() for i in range(len(A))])   # per passage
            print(f"step {s} {name}: mean formation importance {out[f'A_{name}_{s}'].mean():+.3e}", flush=True)
    ok = ~out["target_eot"]
    out["B_all"] = np.array([out["B_all"][i][ok[i]].mean() for i in range(len(ok))])   # per passage; B_l1 stays per token
    np.savez_compressed(a.out, **out)
    json.dump(info, open(a.out.replace(".npz", ".json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="teacher run directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--formation", action="store_true", help="Fig. 3 scores instead of the schedule's passage scores")
    ap.add_argument("--n", type=int, default=200000, help="training passages to score (default mode)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    circuit = find_circuit(a.teacher)
    print("circuit:", ", ".join(f"L{l}H{h}" for l, h in circuit))
    if a.formation:
        score_formation(a, circuit)
    else:
        score_training_passages(a, circuit[1:])
    print("wrote", a.out)
