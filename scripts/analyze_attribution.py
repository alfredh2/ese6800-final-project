"""Compare formation (A) and usage (B) scores from scripts/circuit_attribution.py.
Usage: python scripts/analyze_attribution.py results/text/attribution_mix.npz [--top 0.01] [--plot OUT.png]
For each formation score (each progress measure, per checkpoint and summed over the window, learning-rate weighted):
  rho(A,B)        Spearman correlation with usage B (whole circuit), over tokens and over windows (window = mean)
  rho(A,loss)     ... with the token's loss at that checkpoint (control: does A just pick hard tokens?)
  rho(A,B|loss)   partial Spearman correlation of A and B controlling for loss (ranks residualized on loss ranks)
  top overlap     share of the top-q A tokens that are also top-q B tokens (chance = q)
  ind2 / web      share of induction-predictable tokens (2-token prefix rule) / of web tokens in the top-q A set
Reference rows: B itself and plain loss (as if they were A), so the table shows what 'random' and 'hard tokens' give.
End-of-text targets are excluded."""
import argparse
import json

import numpy as np


def ranks(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def partial_spearman(a, b, c):
    ra, rb, rc = ranks(a), ranks(b), ranks(c)
    res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def top(x, q):
    return x >= np.quantile(x, 1 - q)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--top", type=float, default=0.01)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    z = dict(np.load(a.npz))
    info = json.load(open(a.npz.replace(".npz", ".json")))
    ok = ~z["target_eot"]
    web = np.repeat(z["corpus"][:, None], ok.shape[1], 1)
    flat = lambda x: x[ok]
    win = lambda x: np.array([x[i][ok[i]].mean() for i in range(len(x))])
    B, loss_final = z["B_all"], z["loss_final"]
    steps = [int(s) for s in info["steps"]]
    lr = {int(k): (v or 1.0) for k, v in info["lr"].items()}
    names = sorted({k.split("_")[1] for k in z if k.startswith("A_")})
    q = a.top
    base_ind2, base_web = flat(z["ind2"]).mean(), flat(web).mean()
    tb = top(flat(B), q)
    print(f"pool: {ok.sum()} target tokens in {len(B)} windows; web share {base_web:.2f}; ind2 share {base_ind2:.3f}")
    print(f"B (whole circuit): mean {flat(B).mean():+.4f}, on ind2 tokens {flat(B)[flat(z['ind2'])].mean():+.3f}, "
          f"else {flat(B)[~flat(z['ind2'])].mean():+.3f}; web {flat(B)[flat(web) == 1].mean():+.4f}, "
          f"TinyStories {flat(B)[flat(web) == 0].mean():+.4f}")
    for k in ("B_l0", "B_l1"):
        if k in z:
            print(f"rho({k}, B_all) {spearman(flat(z[k]), flat(B)):+.3f}")
    hdr = f"{'score':<22} {'rho(A,B)':>8} {'win':>6} {'rho(A,loss)':>11} {'rho(A,B|loss)':>13} {'top':>6} {'ind2':>6} {'web':>6}"
    print(f"\ntop q = {q}; chance overlap {q:.3f}; base ind2 {base_ind2:.3f}; base web {base_web:.2f}\n{hdr}")

    def row(label, A, loss):
        fa, fb, fl = flat(A), flat(B), flat(loss)
        ta = top(fa, q)
        print(f"{label:<22} {spearman(fa, fb):+8.3f} {spearman(win(A), win(B)):+6.3f} {spearman(fa, fl):+11.3f} "
              f"{partial_spearman(fa, fb, fl):+13.3f} {(ta & tb).sum() / ta.sum():6.3f} "
              f"{flat(z['ind2'])[ta].mean():6.3f} {flat(web)[ta].mean():6.2f}")

    row("[ref] B itself", B, loss_final)
    row("[ref] loss (final)", loss_final, loss_final)
    for n in names:
        total = sum(lr[s] * z[f"A_{n}_{s}"] for s in steps)
        for s in steps:
            row(f"A {n} @{s}", z[f"A_{n}_{s}"], z[f"loss_{s}"])
        row(f"A {n} (sum)", total, z[f"loss_{steps[0]}"])
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(names), figsize=(5 * len(names), 4.2), squeeze=False)
        for i, n in enumerate(names):
            total = flat(sum(lr[s] * z[f"A_{n}_{s}"] for s in steps))
            sel = np.random.default_rng(0).choice(len(total), size=min(20000, len(total)), replace=False)
            c = np.where(flat(web)[sel] == 1, "#eb6834", "#2a78d6")
            ax[0, i].scatter(ranks(total)[sel] / len(total), ranks(flat(B))[sel] / len(total), s=2, c=c, alpha=0.3)
            ax[0, i].set_title(f"A {n} (sum) vs B: rho {spearman(total, flat(B)):+.2f}", fontsize=10, loc="left")
            ax[0, i].set_xlabel("A rank (formation)")
            ax[0, i].set_ylabel("B rank (usage)")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print("wrote", a.plot)
