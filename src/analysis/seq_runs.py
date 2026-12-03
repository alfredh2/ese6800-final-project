"""Post-hoc checkpoint sweep for a sequence run: track one fixed circuit through every saved checkpoint.

As in Phase 2, the circuit is selected at the final checkpoint (its own previous-token and induction heads) unless
given, then the full induction progress measures, including attribution with layer-matched controls, are computed at
every checkpoint on the run's fixed paired evaluation batch. For a KD student pass the teacher's paired gap as
`reference_gap`, so `gap_frac` and the `icl` milestone mean "fraction of the teacher's induction gap".
Writes <run_dir>/progress.jsonl and <run_dir>/milestones.json.
"""
import json
import os

from ..seq_train import eval_batch, load_seq_model, lookup_eval_batch, run_seq_config
from .induction import InductionThresholds, induction_milestones, induction_progress
from .lookup import lookup_milestones, lookup_progress
from .loading import checkpoint_steps


def final_gap(run_dir, device="cpu"):
    """The paired gap of a run's last checkpoint on its own evaluation batch (e.g. a teacher's reference gap)."""
    m, cfg = load_seq_model(run_dir, device=device)
    return induction_progress(m, eval_batch(cfg, device))["gap"]


def sweep_run(run_dir, circuit=None, reference_gap=None, device="cpu", steps=None, mode="mean", n_random=20,
              thresholds=InductionThresholds(), write=True):
    cfg = run_seq_config(run_dir)
    ev = eval_batch(cfg, device)
    ev_look = lookup_eval_batch(cfg, device) if cfg.data.mixture else None
    all_steps = checkpoint_steps(run_dir)
    if circuit is None:
        final, _ = load_seq_model(run_dir, all_steps[-1], device)
        circuit = induction_progress(final, ev)["own_circuit"]
    rows = []
    for s in steps or all_steps:
        m, _ = load_seq_model(run_dir, s, device)
        r = dict(step=s, **induction_progress(m, ev, circuit, reference_gap, n_random, mode=mode))
        if ev_look is not None:
            r.update(lookup_progress(m, ev_look))
        rows.append(r)
    ms = induction_milestones(rows, thresholds, reference_gap)
    if ev_look is not None:
        ms.update(lookup_milestones(rows, window_steps=thresholds.window_steps))
    ms["circuit"] = [list(c) for c in circuit]
    if write:
        with open(os.path.join(run_dir, "progress.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        with open(os.path.join(run_dir, "milestones.json"), "w") as f:
            json.dump(ms, f, indent=2)
    return rows, ms
