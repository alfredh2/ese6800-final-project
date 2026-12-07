"""Training loop for the induction-head experiments: next-token cross-entropy or logit KD on a text corpus, optionally
with the circuit-importance data schedule.

Runs with the same `model.init_seed` and `train.data_seed` start from identical weights and see an identical stream of
training windows, so arms of the same seed differ only in the objective and the schedule. Every `eval_every` steps
the run logs the training loss, the validation text loss and the induction progress measures (src/analysis/) on fixed
evaluation batches. Elapsed time excludes evaluation and checkpointing. FLOPs are analytic (fwd + bwd = 3x fwd); a
live KD teacher's forwards and the schedule's one-off passage scoring are added.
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
from .analysis.text import text_progress, text_repeat_progress
from .checkpointing import env_info, log_spaced_steps
from .losses import ce_loss, kd_loss
from .seq_data import SeqDataConfig, paired_batch, sample_train_batch
from .seq_model import SeqModelConfig, build_seq_model, seq_forward_flops
from .text_data import load_text, text_eval_batch, text_repeat_batch, windows as text_windows


@dataclass
class SeqTrainConfig:
    steps: int = 5000
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.99)
    warmup_steps: int = 0       # linear warmup, then constant
    seed: int = 0
    data_seed: int = 0          # training stream
    eval_seed: int = 12345      # fixed paired evaluation batch, never used for training
    eval_size: int = 128        # aligned evaluation sequences (plus as many shuffled controls)
    eval_every: int = 50
    ckpt_every: int = 100
    ckpt_log_points: int = 20
    ckpt_opt_every: int = 500   # checkpoints at multiples of this (and the last) also store optimizer + scheduler
    opt_state_steps: tuple = ()  # further checkpoints that store optimizer state (formation attribution needs Adam's state)
    text_eval_size: int = 16    # validation windows in the text evaluation batch
    text_rep_size: int = 32     # segments in the repeated-text induction probe (0 = off)
    float64_loss: bool = True   # float64 training loss (repo default); set False for large vocabularies (memory)
    amp: bool = False           # CUDA only: fp16 autocast for the training forward/backward with a GradScaler (loss in
                                # float32; evaluation stays float32). fp16 rather than bf16: Turing GPUs lack bf16
    loss: str = "ce"            # "ce" or "kd"
    kd_alpha: float = 0.5
    kd_temperature: float = 2.0
    teacher_dir: str = ""       # KD: teacher run directory (its final checkpoint runs live on every batch)
    device: str = "auto"
    run_dir: str = "results/induction_heads/run"
    # priority data schedule: while active, the first round(priority_frac * batch_size) windows of every batch are
    # replaced by windows drawn uniformly from the top `priority_top` fraction of the windows scored in priority_file
    # (induction_heads/score_passages.py; ranked by priority_key, the teacher circuit's importance B). The normal
    # stream is still drawn in full, so after the schedule ends the data are exactly those of the unscheduled run.
    # It ends at the first evaluation where priority_stop_metric >= priority_stop_value, or after priority_until steps.
    priority_file: str = ""
    priority_key: str = "B"
    priority_top: float = 0.1
    priority_frac: float = 0.5
    priority_until: int = 0     # hard cap (steps); 0 = no cap
    priority_stop_metric: str = ""
    priority_stop_value: float = 0.0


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
    cfg.train.opt_state_steps = tuple(cfg.train.opt_state_steps)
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
    m = build_seq_model(cfg.model, cfg.data.vocab, cfg.data.seq_len).to(device)
    m.load_state_dict(torch.load(os.path.join(run_dir, "checkpoints", f"step_{step:07d}.pt"), map_location=device)["model"])
    m.eval()
    return m, cfg


def eval_batch(cfg, device):
    return paired_batch(cfg.data, cfg.train.eval_size, torch.Generator().manual_seed(cfg.train.eval_seed), device)


def resolve_device(name):
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    assert name in ("auto", "cpu", "cuda"), name
    return "cpu"


def _flat(logits, tokens):
    return logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1)


def lr_factor(tc, s):
    """Learning-rate multiplier after s optimizer steps: linear warmup, then constant."""
    return min(1.0, (s + 1) / tc.warmup_steps) if tc.warmup_steps else 1.0


def train_seq(cfg):
    tc = cfg.train
    device = resolve_device(tc.device)
    os.makedirs(tc.run_dir, exist_ok=True)
    torch.manual_seed(tc.seed)
    model = build_seq_model(cfg.model, cfg.data.vocab, cfg.data.seq_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    with open(os.path.join(tc.run_dir, "run_info.json"), "w") as f:
        json.dump({"config": cfg.to_dict(), "config_hash": cfg.hash(), "env": env_info(device), "n_params": n_params},
                  f, indent=2)

    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=tc.betas)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(tc, s))
    amp = tc.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    data_gen = torch.Generator().manual_seed(tc.data_seed)
    ev = eval_batch(cfg, device)
    meta = load_text(cfg.data.text_dir)["meta"]
    assert cfg.data.vocab == meta["vocab"], f"data.vocab must equal the tokenizer vocab ({meta['vocab']})"
    ev_text = text_eval_batch(cfg.data, tc.text_eval_size, torch.Generator().manual_seed(tc.eval_seed + 2), device)
    ev_rep = None
    if tc.text_rep_size > 0:
        ev_rep = text_repeat_batch(cfg.data, tc.text_rep_size, torch.Generator().manual_seed(tc.eval_seed + 3), device)

    B = tc.batch_size
    cost = dict(loss=tc.loss, n_params=n_params, student_flops_per_step=3 * seq_forward_flops(model, B),
                teacher_flops_per_step=0, teacher_oneoff_flops=0, teacher_oneoff_s=0.0)
    teacher = None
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
        cost["teacher_flops_per_step"] = seq_forward_flops(teacher, B)   # live teacher on every batch
    prio_pool, prio_n, prio_active = None, 0, False

    def load_pool(path, key):
        pz = np.load(path)
        score = pz[key]
        keep = score >= np.quantile(score, 1 - tc.priority_top)
        return pz["offsets"][keep].astype(np.int64), (float(pz["flops"]) if "flops" in pz else 0.0)

    if tc.priority_file:
        prio_pool, f1 = load_pool(tc.priority_file, tc.priority_key)
        prio_n = int(round(tc.priority_frac * tc.batch_size))
        prio_active = prio_n > 0
        cost["priority_pool"] = len(prio_pool)
        cost["priority_oneoff_flops"] = f1
        cost["teacher_oneoff_flops"] += cost["priority_oneoff_flops"]
        train_arr = load_text(cfg.data.text_dir)["train"]

    ckpts = set(log_spaced_steps(tc.steps, tc.ckpt_log_points, tc.ckpt_every)) | set(tc.opt_state_steps)
    flops_per_step = cost["student_flops_per_step"] + cost["teacher_flops_per_step"]
    rows, elapsed = [], 0.0
    log_path = os.path.join(tc.run_dir, "metrics.jsonl")
    open(log_path, "w").close()

    def checkpoint(step):
        d = os.path.join(tc.run_dir, "checkpoints")
        os.makedirs(d, exist_ok=True)
        full = step == tc.steps or (tc.ckpt_opt_every > 0 and step % tc.ckpt_opt_every == 0) or step in tc.opt_state_steps
        payload = {"step": step, "model": model.state_dict()}
        if full:
            payload.update(optimizer=opt.state_dict(), scheduler=sched.state_dict())
            if amp:
                payload["scaler"] = scaler.state_dict()
        torch.save(payload, os.path.join(d, f"step_{step:07d}.pt"))
        with open(os.path.join(d, f"step_{step:07d}.json"), "w") as f:
            json.dump({"step": step, "config_hash": cfg.hash(), "seed": tc.seed, "resumable": full}, f)

    def evaluate(step, train_loss):
        nonlocal prio_active
        model.eval()
        r = induction_progress(model, ev)
        r.update(text_progress(model, ev_text, cfg.data))
        if ev_rep is not None:
            r.update(text_repeat_progress(model, ev_rep))
        model.train()
        r = dict(step=step, train_loss=train_loss, elapsed_s=elapsed, train_flops=step * flops_per_step
                 + cost["teacher_oneoff_flops"], lr=opt.param_groups[0]["lr"], **r)
        if prio_pool is not None:
            if prio_active and ((tc.priority_stop_metric and r.get(tc.priority_stop_metric, float("-inf"))
                                 >= tc.priority_stop_value) or (tc.priority_until and step >= tc.priority_until)):
                prio_active = False
                cost["priority_end_step"] = step
            r["priority_active"] = prio_active
        rows.append(r)
        with open(log_path, "a") as f:
            f.write(json.dumps(r) + "\n")

    model.train()
    evaluate(0, None)
    checkpoint(0)
    for step in range(1, tc.steps + 1):
        sync(); t0 = time.perf_counter()
        x = sample_train_batch(cfg.data, B, data_gen, device)
        if prio_active:                               # an independent per-step draw from the pool
            g = torch.Generator().manual_seed(tc.data_seed * 1_000_003 + step)
            pick = prio_pool[torch.randint(0, len(prio_pool), (prio_n,), generator=g).numpy()]
            x[:prio_n] = text_windows(train_arr, pick.tolist(), cfg.data.seq_len).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
            if teacher is not None:
                with torch.no_grad():
                    tl = teacher(x)
        s2, y = _flat(logits.float(), x)
        if teacher is None:
            loss = ce_loss(s2, y, tc.float64_loss)
        else:
            loss, _, _ = kd_loss(s2, _flat(tl.float(), x)[0], y, tc.kd_alpha, tc.kd_temperature, float64=tc.float64_loss)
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
    summary = dict(final={k: v for k, v in rows[-1].items() if not isinstance(v, list)}, milestones=ms,
                   cost=dict(cost, student_train_flops=tc.steps * cost["student_flops_per_step"],
                             total_train_flops=rows[-1]["train_flops"], student_train_time_s=elapsed),
                   budget_steps=tc.steps)
    with open(os.path.join(tc.run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return model, rows, summary
