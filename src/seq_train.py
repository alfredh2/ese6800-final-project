"""Training loop for the sequence (induction-head) experiments: supervised next-token CE or logit KD.

Paired design, as in Phases 1-3: a supervised student and a KD student with the same `model.init_seed` (saved init,
reloaded via `train.init_path`) and the same `train.data_seed` see identical initial weights and an identical
stream of training sequences, so they differ only in the objective.

Data regimes:
  n_train_sequences = 0  fresh sequences every step (no train/test gap is possible); a KD teacher then runs live on
                         every batch and its forward FLOPs are charged per step.
  n_train_sequences > 0  a fixed finite set, sampled once from data_seed; KD teacher logits are cached once (a one-off
                         cost, as in the modular-addition phases). Keep it large relative to the parameter count, so
                         that memorizing random sequences is not an available solution.

Evaluation uses a fixed paired batch (`src.seq_data.paired_batch`, its own seed) and the induction progress
measures without attribution (cheap; done online); in a mixture also a fixed lookup-family batch and its measures. Attribution with a tracked circuit is post hoc on the saved
checkpoints (`src/analysis/seq_runs.py`), because the circuit is selected at the final checkpoint.
Elapsed time excludes evaluation and checkpointing. FLOPs are analytic (fwd + bwd = 3x fwd).
"""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
import time
import numpy as np
import torch
import yaml

from .analysis.induction import induction_milestones, induction_progress
from .analysis.lookup import lookup_milestones, lookup_progress
from .analysis.text import text_progress, text_repeat_progress
from .checkpointing import env_info, log_spaced_steps
from .losses import ce_loss, kd_loss
from .seq_data import SeqDataConfig, lookup_batch, paired_batch, sample_train_batch, transition_matrix
from .seq_model import SeqModelConfig, build_seq_model, seq_forward_flops


@dataclass
class SeqTrainConfig:
    steps: int = 5000
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.99)
    warmup_steps: int = 0
    lr_decay: str = "none"      # "none" | "cosine" | "linear": from decay_start, anneal to min_lr_frac * lr at `steps`
    decay_start: int = 0
    min_lr_frac: float = 0.1
    seed: int = 0
    data_seed: int = 0          # training stream; identical across a supervised / KD pair
    eval_seed: int = 12345      # fixed paired evaluation batch, never used for training
    eval_size: int = 128        # aligned evaluation sequences (plus as many shuffled controls)
    eval_every: int = 50
    ckpt_every: int = 100
    ckpt_log_points: int = 20
    ckpt_opt_every: int = 500   # checkpoints at multiples of this (and the last) also store optimizer + scheduler (resumable)
    n_train_sequences: int = 0  # 0 = fresh data every step (text mode: must be 0; the corpus is the data)
    text_eval_size: int = 16    # text mode: number of validation windows in the text evaluation batch
    text_rep_size: int = 32     # text mode: segments in the repeated-text induction probe (0 = off)
    float64_loss: bool = True   # float64 training loss (repo default); set False for large vocabularies (memory)
    amp: bool = False           # CUDA only: fp16 autocast for the training forward/backward with a GradScaler (loss in
                                # float32; evaluation stays float32). fp16 rather than bf16: Turing GPUs lack bf16
    loss: str = "ce"            # "ce" or "kd"
    kd_alpha: float = 0.5
    kd_temperature: float = 2.0
    kd_teacher_temperature: float = 0.0   # 0 -> same as kd_temperature
    teacher_dir: str = ""
    device: str = "auto"
    threads: int = 0            # torch.set_num_threads when > 0
    run_dir: str = "results/seq/run"
    init_path: str = ""         # load initial weights from here (created if missing)
    # priority data schedule (text mode): while active, the first round(priority_frac * batch_size) windows of every
    # batch are replaced by windows drawn uniformly from the top `priority_top` fraction of the windows scored in
    # priority_file (scripts/score_windows.py; ranked by priority_key, e.g. a teacher circuit's usage B). The normal
    # stream is still drawn in full, so after the schedule ends the data are exactly those of the unscheduled run.
    # It ends at the first evaluation where priority_stop_metric >= priority_stop_value, or after priority_until steps.
    priority_file: str = ""
    priority_key: str = "B"
    priority_top: float = 0.1
    priority_frac: float = 0.5
    priority_until: int = 0     # hard cap (steps); 0 = no cap
    priority_stop_metric: str = ""
    priority_stop_value: float = 0.0
    # optional second phase of the file schedule: at the first evaluation where priority_switch_metric >=
    # priority_switch_value (or at step priority_switch_until at the latest; 0 = no cap) the pool becomes the top
    # priority_top of priority_file2 by priority_key2 ("" = priority_key). The stop rule above applies in both phases.
    priority_file2: str = ""
    priority_key2: str = ""
    priority_switch_metric: str = ""
    priority_switch_value: float = 0.0
    priority_switch_until: int = 0
    # online formation schedule (instead of priority_file): the pool is rebuilt from the student itself. Every
    # online_every steps (at steps 1, 1 + online_every, ...) while the schedule is active: d = P grad M for the
    # student's progress measure M = priority_online ("behavior": induction gain on online_rep_size repeated segments
    # of training text, src/analysis/attribution.py) with P from the live Adam state; online_candidates fresh training
    # windows are scored by A = -dloss/dtheta . d (forward-mode, mean over each window's targets) and the top
    # priority_top of them become the pool. Same batch replacement and stop rule as the file schedule; the scoring
    # FLOPs (counted as 3 forwards per candidate and fwd + bwd for M) and time are charged to the run.
    priority_online: str = ""
    online_every: int = 50
    online_candidates: int = 1024
    online_rep_size: int = 32
    online_chunk: int = 8


@dataclass
class SeqConfig:
    data: SeqDataConfig = field(default_factory=SeqDataConfig)
    model: SeqModelConfig = field(default_factory=SeqModelConfig)
    train: SeqTrainConfig = field(default_factory=SeqTrainConfig)

    def to_dict(self):
        return asdict(self)

    def hash(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def _coerce(cls, section):
    """Convert values to the dataclass fields' declared numeric types: YAML reads e.g. '3e-3' (no decimal point) as a
    string, and dotted overrides go through YAML."""
    import dataclasses
    types = {f.name: f.type for f in dataclasses.fields(cls)}
    out = {}
    for k, v in section.items():
        t = types.get(k)
        if t in (float, "float") and isinstance(v, (str, int)) and not isinstance(v, bool):
            v = float(v)
        elif t in (int, "int") and isinstance(v, str):
            v = int(float(v))
        out[k] = v
    return out


def seq_config_from_dict(raw):
    cfg = SeqConfig(SeqDataConfig(**_coerce(SeqDataConfig, raw.get("data", {}))),
                    SeqModelConfig(**_coerce(SeqModelConfig, raw.get("model", {}))),
                    SeqTrainConfig(**_coerce(SeqTrainConfig, raw.get("train", {}))))
    cfg.train.betas = tuple(cfg.train.betas)
    return cfg


def load_seq_config(path=None, overrides=(), base=None):
    """YAML (optional) or a config dict `base` (e.g. a run's run_info config), plus dotted overrides such as
    'train.steps=2000' or 'data.vocab=128'."""
    raw = json.loads(json.dumps(base)) if base else {}
    if path:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    for o in overrides:
        key, val = o.split("=", 1)
        sec, name = key.split(".")
        raw.setdefault(sec, {})[name] = yaml.safe_load(val)
    return seq_config_from_dict(raw)


def run_seq_config(run_dir):
    return seq_config_from_dict(json.load(open(os.path.join(run_dir, "run_info.json")))["config"])


def load_seq_model(run_dir, step=None, device="cpu"):
    """Model from a run directory at `step` (default: the final step of the run's budget or its last checkpoint)."""
    from .analysis.loading import checkpoint_steps
    cfg = run_seq_config(run_dir)
    step = checkpoint_steps(run_dir)[-1] if step is None else step
    m = build_seq_model(cfg.model, cfg.data.model_vocab, cfg.data.seq_len).to(device)
    m.load_state_dict(torch.load(os.path.join(run_dir, "checkpoints", f"step_{step:07d}.pt"), map_location=device)["model"])
    m.eval()
    return m, cfg


def eval_batch(cfg, device):
    return paired_batch(cfg.data, cfg.train.eval_size, torch.Generator().manual_seed(cfg.train.eval_seed), device)


def lookup_eval_batch(cfg, device):
    """Fixed lookup-family evaluation batch (mixtures only), seeded apart from the induction batch."""
    return lookup_batch(cfg.data, cfg.train.eval_size, torch.Generator().manual_seed(cfg.train.eval_seed + 1), device)


def resolve_device(name):
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    assert name in ("auto", "cpu", "cuda"), name
    return "cpu"


def _flat(logits, tokens):
    return logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1)


def resumable_step(run_dir):
    """Latest checkpoint step of a run that stores optimizer state (None if there is none)."""
    from .analysis.loading import checkpoint_steps
    for s in reversed(checkpoint_steps(run_dir)):
        if "optimizer" in torch.load(os.path.join(run_dir, "checkpoints", f"step_{s:07d}.pt"), map_location="cpu"):
            return s
    return None


def fork_run(src, dst, step):
    """Branch run `src` at checkpoint `step` (which must store optimizer state) into a new run directory `dst`:
    copies init, run_info, metrics rows up to `step` and checkpoints up to `step` (hard links where possible). Then
    `train_seq(cfg with run_dir=dst, resume=True)` continues it, with whatever hyperparameters cfg sets. The source
    run is left untouched; both branches see the same training-data stream from `step` on."""
    import shutil
    from .analysis.loading import checkpoint_steps
    assert not os.path.exists(dst), f"{dst} already exists"
    ck = os.path.join(src, "checkpoints", f"step_{step:07d}.pt")
    assert "optimizer" in torch.load(ck, map_location="cpu"), f"checkpoint {step} of {src} has no optimizer state"
    os.makedirs(os.path.join(dst, "checkpoints"))
    link = lambda a, b: os.link(a, b) if hasattr(os, "link") else shutil.copy2(a, b)
    for s in checkpoint_steps(src):
        if s <= step:
            for ext in (".pt", ".json"):
                a = os.path.join(src, "checkpoints", f"step_{s:07d}{ext}")
                if os.path.exists(a):
                    try:
                        link(a, os.path.join(dst, "checkpoints", f"step_{s:07d}{ext}"))
                    except OSError:
                        shutil.copy2(a, os.path.join(dst, "checkpoints", f"step_{s:07d}{ext}"))
    shutil.copy2(os.path.join(src, "init.pt"), os.path.join(dst, "init.pt"))
    rows = [r for r in map(json.loads, open(os.path.join(src, "metrics.jsonl"))) if r["step"] <= step]
    with open(os.path.join(dst, "metrics.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    info = json.load(open(os.path.join(src, "run_info.json")))
    info["forked_from"] = {"run": src, "step": step}
    with open(os.path.join(dst, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)


def lr_factor(tc, s):
    """Learning-rate multiplier after s optimizer steps: linear warmup, then constant, or (lr_decay) annealed from
    decay_start to min_lr_frac at tc.steps. A run forked or resumed with a decay set decays from wherever it resumes
    (e.g. fork a constant-lr run at step k with decay_start=k)."""
    import math
    f = min(1.0, (s + 1) / tc.warmup_steps) if tc.warmup_steps else 1.0
    if tc.lr_decay != "none" and s >= tc.decay_start:
        t = min(1.0, (s - tc.decay_start) / max(1, tc.steps - tc.decay_start))
        if tc.lr_decay == "cosine":
            f *= tc.min_lr_frac + (1 - tc.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t))
        elif tc.lr_decay == "linear":
            f *= 1 - (1 - tc.min_lr_frac) * t
        else:
            raise ValueError(tc.lr_decay)
    return f


def train_seq(cfg, resume=False):
    """Train (or, with resume=True, continue `cfg.train.run_dir` from its latest resumable checkpoint up to
    cfg.train.steps). A resumed run reloads model, optimizer and scheduler state and replays the training-data
    generator up to the resume step, so it continues exactly as an uninterrupted run would (same batches, same
    metrics); only wall-clock may differ."""
    tc = cfg.train
    device = resolve_device(tc.device)
    if tc.threads > 0:
        torch.set_num_threads(tc.threads)
    os.makedirs(tc.run_dir, exist_ok=True)
    torch.manual_seed(tc.seed)

    model = build_seq_model(cfg.model, cfg.data.model_vocab, cfg.data.seq_len).to(device)
    start, payload, prior = 0, None, {}
    if resume:
        start = resumable_step(tc.run_dir)
        assert start is not None, f"no checkpoint with optimizer state in {tc.run_dir}"
        assert tc.steps > start, (tc.steps, start)
        payload = torch.load(os.path.join(tc.run_dir, "checkpoints", f"step_{start:07d}.pt"), map_location=device)
        model.load_state_dict(payload["model"])
        prior = json.load(open(os.path.join(tc.run_dir, "run_info.json")))
    else:
        init_path = tc.init_path or os.path.join(tc.run_dir, "init.pt")
        if os.path.exists(init_path):
            model.load_state_dict(torch.load(init_path, map_location=device)["model"])
        else:
            os.makedirs(os.path.dirname(init_path) or ".", exist_ok=True)
            torch.save({"model": model.state_dict()}, init_path)
        torch.save({"model": model.state_dict()}, os.path.join(tc.run_dir, "init.pt"))
    n_params = sum(p.numel() for p in model.parameters())
    resumed = [{"from_step": start, "to_steps": tc.steps, "lr": tc.lr, "weight_decay": tc.weight_decay}] if resume else []
    info = {"config": cfg.to_dict(), "config_hash": cfg.hash(), "env": env_info(device), "n_params": n_params,
            "resumes": prior.get("resumes", []) + resumed}
    if prior.get("forked_from"):
        info["forked_from"] = prior["forked_from"]
    with open(os.path.join(tc.run_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=tc.betas)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(tc, s))
    amp = tc.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if payload is not None:
        opt.load_state_dict(payload["optimizer"])
        if amp and "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        if "scheduler" in payload:
            sched.load_state_dict(payload["scheduler"])
        else:                                         # checkpoints written before scheduler state was saved
            sched.last_epoch = start
        # the config's hyperparameters take precedence over those saved with the optimizer, so a resumed run can
        # change lr / weight decay / betas (e.g. an lr bump from a checkpoint); Adam's moment estimates are kept
        sched.base_lrs = [tc.lr for _ in opt.param_groups]
        for g in opt.param_groups:
            g.update(initial_lr=tc.lr, weight_decay=tc.weight_decay, betas=tuple(tc.betas),
                     lr=tc.lr * sched.lr_lambdas[0](sched.last_epoch))

    T = transition_matrix(cfg.data)
    data_gen = torch.Generator().manual_seed(tc.data_seed)
    train_set = None
    if tc.n_train_sequences > 0:
        train_set = sample_train_batch(cfg.data, tc.n_train_sequences, data_gen, T=T)   # CPU; batches moved per step
    ev = eval_batch(cfg, device)
    ev_look = lookup_eval_batch(cfg, device) if cfg.data.mixture else None
    ev_text, ev_rep = None, None
    if cfg.data.text:
        from .text_data import load_text, text_eval_batch, text_repeat_batch
        meta = load_text(cfg.data.text_dir)["meta"]
        assert cfg.data.vocab == meta["vocab"], f"data.vocab must equal the tokenizer vocab ({meta['vocab']})"
        assert tc.n_train_sequences == 0, "text mode samples windows from the corpus"
        ev_text = text_eval_batch(cfg.data, tc.text_eval_size, torch.Generator().manual_seed(tc.eval_seed + 2), device)
        if tc.text_rep_size > 0:
            ev_rep = text_repeat_batch(cfg.data, tc.text_rep_size, torch.Generator().manual_seed(tc.eval_seed + 3), device)

    B = tc.batch_size
    cost = dict(loss=tc.loss, n_params=n_params, student_flops_per_step=3 * seq_forward_flops(model, B),
                teacher_flops_per_step=0, teacher_oneoff_flops=0, teacher_oneoff_s=0.0)
    teacher, teacher_logits = None, None
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    if tc.loss == "kd":
        teacher, tcfg = load_seq_model(tc.teacher_dir, device=device)
        for p in teacher.parameters():
            p.requires_grad_(False)
        assert tcfg.data == cfg.data, "teacher and student must be trained on the same data distribution"
        tsum = os.path.join(tc.teacher_dir, "summary.json")
        if os.path.exists(tsum):
            cost["teacher_train_flops"] = json.load(open(tsum))["cost"]["student_train_flops"]
        else:                                                       # teacher run stopped early: its logged FLOPs
            cost["teacher_train_flops"] = [json.loads(l) for l in open(os.path.join(tc.teacher_dir, "metrics.jsonl"))][-1]["train_flops"]
        if train_set is not None:                                   # cache once
            sync(); t0 = time.perf_counter()
            with torch.no_grad():
                teacher_logits = torch.cat([teacher(train_set[i:i + 512].to(device)).cpu()
                                            for i in range(0, len(train_set), 512)])
            sync()
            cost.update(teacher_oneoff_flops=seq_forward_flops(teacher, len(train_set)),
                        teacher_oneoff_s=time.perf_counter() - t0)
        else:                                                       # live teacher on every batch
            cost["teacher_flops_per_step"] = seq_forward_flops(teacher, B)
    prio_pool, prio_n, prio_active, prio_phase, prio_pool2 = None, 0, False, 1, None

    def load_pool(path, key):
        pz = np.load(path)
        score = pz[key]
        keep = score >= np.quantile(score, 1 - tc.priority_top)
        return pz["offsets"][keep].astype(np.int64), (float(pz["flops"]) if "flops" in pz else 0.0)

    if tc.priority_file:
        assert cfg.data.text, "priority schedules sample corpus windows (text mode)"
        from .text_data import windows as text_windows
        prio_pool, f1 = load_pool(tc.priority_file, tc.priority_key)
        prio_n = int(round(tc.priority_frac * tc.batch_size))
        prio_active = prio_n > 0
        cost["priority_pool"] = len(prio_pool)
        if tc.priority_file2:
            prio_pool2, f2 = load_pool(tc.priority_file2, tc.priority_key2 or tc.priority_key)
            cost["priority_pool2"] = len(prio_pool2)
            f1 += f2
        cost["priority_oneoff_flops"] = f1
        cost["teacher_oneoff_flops"] += cost["priority_oneoff_flops"]
        train_arr = load_text(cfg.data.text_dir)["train"]
    online = dict(flops=0.0, M=None)
    if tc.priority_online:
        assert cfg.data.text and not tc.priority_file, "online schedules sample corpus windows (text mode)"
        from .text_data import windows as text_windows
        train_arr = load_text(cfg.data.text_dir)["train"]
        prio_n = int(round(tc.priority_frac * tc.batch_size))
        prio_active = prio_n > 0
        cost["priority_pool"] = max(1, int(round(tc.priority_top * tc.online_candidates)))

    def online_refresh(step):
        """Rebuild the priority pool from the student's own formation scores (see SeqTrainConfig.priority_online)."""
        from .analysis.attribution import adam_preconditioner, formation_direction, formation_scores
        from .text_data import repeat_segments
        eot, L, P = meta["eot"], cfg.data.seq_len, cfg.data.probe_len // 2
        g = torch.Generator().manual_seed(tc.data_seed * 2_000_003 + step)
        rep = repeat_segments(train_arr, eot, tc.online_rep_size, P, g, device)
        off = torch.randint(0, len(train_arr) - L + 1, (tc.online_candidates,), generator=g).numpy()
        pre = adam_preconditioner(model, opt.state_dict()) if opt.state else None
        d, M = formation_direction(model, rep, tc.priority_online, None, pre)
        tok = text_windows(train_arr, off.tolist(), L).to(device)
        A = formation_scores(model, tok, d, chunk=tc.online_chunk, amp=amp)
        ok = (tok[:, 1:] != eot).float()
        win = ((A * ok).sum(1) / ok.sum(1).clamp_min(1)).cpu().numpy()
        k = cost["priority_pool"]
        model.zero_grad(set_to_none=True)
        online["M"] = M
        online["flops"] += (3 * seq_forward_flops(model, tc.online_candidates)
                            + 3 * seq_forward_flops(model, 2 * tc.online_rep_size) * (2 * P + 1) / L)
        return off[np.argsort(-win, kind="stable")[:k]].astype(np.int64)

    idx_gen = torch.Generator().manual_seed(tc.data_seed + 1)
    ckpts = set(log_spaced_steps(tc.steps, tc.ckpt_log_points, tc.ckpt_every))
    flops_per_step = cost["student_flops_per_step"] + cost["teacher_flops_per_step"]
    rows, elapsed = [], 0.0
    log_path = os.path.join(tc.run_dir, "metrics.jsonl")
    if resume:
        rows = [r for r in map(json.loads, open(log_path)) if r["step"] <= start]
        elapsed = rows[-1]["elapsed_s"]
        if prio_pool is not None or tc.priority_online:
            prio_active = rows[-1].get("priority_active", prio_active)
        if prio_pool2 is not None and rows[-1].get("priority_phase", 1) == 2:
            prio_phase, prio_pool = 2, prio_pool2
        if tc.priority_online:                       # pools are rebuilt at steps 1 + k * online_every: exact resume
            assert not prio_active or start % tc.online_every == 0, (start, tc.online_every)
            online["flops"] = rows[-1]["train_flops"] - start * flops_per_step - cost["teacher_oneoff_flops"]
        for _ in range(start):                        # replay the data stream up to the resume step
            if train_set is None:
                sample_train_batch(cfg.data, B, data_gen, T=T)
            else:
                torch.randint(0, len(train_set), (B,), generator=idx_gen)
    with open(log_path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    def checkpoint(step):
        d = os.path.join(tc.run_dir, "checkpoints")
        os.makedirs(d, exist_ok=True)
        full = step == tc.steps or (tc.ckpt_opt_every > 0 and step % tc.ckpt_opt_every == 0)
        payload = {"step": step, "model": model.state_dict()}
        if full:
            payload.update(optimizer=opt.state_dict(), scheduler=sched.state_dict())
            if amp:
                payload["scaler"] = scaler.state_dict()
        torch.save(payload, os.path.join(d, f"step_{step:07d}.pt"))
        with open(os.path.join(d, f"step_{step:07d}.json"), "w") as f:
            json.dump({"step": step, "config_hash": cfg.hash(), "seed": tc.seed, "resumable": full}, f)

    def evaluate(step, train_loss):
        nonlocal prio_active, prio_phase, prio_pool
        model.eval()
        r = induction_progress(model, ev)
        if ev_look is not None:
            r.update(lookup_progress(model, ev_look))
        if ev_text is not None:
            r.update(text_progress(model, ev_text, cfg.data))
        if ev_rep is not None:
            r.update(text_repeat_progress(model, ev_rep))
        model.train()
        r = dict(step=step, train_loss=train_loss, elapsed_s=elapsed, train_flops=step * flops_per_step
                 + cost["teacher_oneoff_flops"] + online["flops"], lr=opt.param_groups[0]["lr"], **r)
        if tc.priority_online:
            r["online_M"] = online["M"]
        if prio_pool2 is not None:
            if prio_active and prio_phase == 1 and (
                    (tc.priority_switch_metric and r.get(tc.priority_switch_metric, float("-inf"))
                     >= tc.priority_switch_value) or (tc.priority_switch_until and step >= tc.priority_switch_until)):
                prio_phase, prio_pool = 2, prio_pool2
                cost["priority_switch_step"] = step
            r["priority_phase"] = prio_phase
        if prio_pool is not None or tc.priority_online:
            if prio_active and ((tc.priority_stop_metric and r.get(tc.priority_stop_metric, float("-inf"))
                                 >= tc.priority_stop_value) or (tc.priority_until and step >= tc.priority_until)):
                prio_active = False
                cost["priority_end_step"] = step
            r["priority_active"] = prio_active
        rows.append(r)
        with open(log_path, "a") as f:
            f.write(json.dumps(r) + "\n")

    model.train()
    if not resume:
        evaluate(0, None)
        checkpoint(0)
    for step in range(start + 1, tc.steps + 1):
        sync(); t0 = time.perf_counter()
        if train_set is None:
            x = sample_train_batch(cfg.data, B, data_gen, device, T=T)
            idx = None
            if prio_active:                           # stateless per-step draw: resumes need no replay
                if tc.priority_online and (step - 1) % tc.online_every == 0:
                    prio_pool = online_refresh(step)
                g = torch.Generator().manual_seed(tc.data_seed * 1_000_003 + step)
                pick = prio_pool[torch.randint(0, len(prio_pool), (prio_n,), generator=g).numpy()]
                x[:prio_n] = text_windows(train_arr, pick.tolist(), cfg.data.seq_len).to(device)
        else:
            idx = torch.randint(0, len(train_set), (B,), generator=idx_gen)
            x = train_set[idx].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
            if teacher is not None and teacher_logits is None:
                with torch.no_grad():
                    tl = teacher(x)
        s2, y = _flat(logits.float(), x)
        if teacher is None:
            loss = ce_loss(s2, y, tc.float64_loss)
        else:
            if teacher_logits is not None:
                tl = teacher_logits[idx].to(device)
            loss, _, _ = kd_loss(s2, _flat(tl.float(), x)[0], y, tc.kd_alpha, tc.kd_temperature,
                                 float64=tc.float64_loss, teacher_temperature=tc.kd_teacher_temperature or None)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        sync(); elapsed += time.perf_counter() - t0
        if step % tc.eval_every == 0 or step in ckpts or step == tc.steps:
            evaluate(step, float(loss.detach()))
        if step in ckpts or (tc.ckpt_opt_every > 0 and step % tc.ckpt_opt_every == 0):
            checkpoint(step)

    ms = induction_milestones(rows)
    if cfg.data.mixture:
        ms.update(lookup_milestones(rows, window_steps=ms["thresholds"]["window_steps"]))
    summary = dict(final={k: v for k, v in rows[-1].items() if not isinstance(v, list)}, milestones=ms,
                   cost=dict(cost, student_train_flops=tc.steps * cost["student_flops_per_step"],
                             total_train_flops=rows[-1]["train_flops"], student_train_time_s=elapsed),
                   budget_steps=tc.steps)
    with open(os.path.join(tc.run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return model, rows, summary
