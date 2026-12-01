"""Supervised training loop (full-batch by default, as in the grokking reference)."""
import json
import os
import time
import torch

from .checkpointing import env_info, load_checkpoint, log_spaced_steps, save_checkpoint
from .data import build_dataset, save_split
from .evaluate import evaluate
from .metrics import MetricsLogger, first_sustained_by_window, first_sustained_step
from .freq_loss import FreqAux, frequency_flops_per_step, frequency_loss, frequency_setup_flops
from .losses import ce_loss, kd_loss
from .model import build_model, forward_flops
from .nonkey import NonKeyPenalty, dominance_check_flops, own_key_dominance


def load_teacher(run_dir, device):
    """Frozen, eval-mode teacher rebuilt from its run dir (final checkpoint)."""
    from .config import Config, DataConfig, ModelConfig, TrainConfig
    c = json.load(open(os.path.join(run_dir, 'run_info.json')))['config']
    cfg = Config(DataConfig(**c['data']), ModelConfig(**c['model']), TrainConfig(**c['train']))
    m = build_model(cfg.model, cfg.data.p).to(device)
    m.load_state_dict(torch.load(os.path.join(run_dir, 'checkpoints', f'step_{cfg.train.steps:07d}.pt'), map_location=device)['model'])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


def train(cfg, resume_from=None):
    tc = cfg.train
    device = tc.device if torch.cuda.is_available() or tc.device == "cpu" else "cpu"
    run_dir = tc.run_dir
    os.makedirs(run_dir, exist_ok=True)

    torch.manual_seed(tc.seed)
    data, split = build_dataset(cfg.data, device)
    save_split(split, os.path.join(run_dir, "split.npz"))
    model = build_model(cfg.model, cfg.data.p).to(device)
    # Fresh saved initialization, so other runs can start from identical weights.
    init_path = tc.init_path or os.path.join(run_dir, "init.pt")
    if os.path.exists(init_path):
        model.load_state_dict(torch.load(init_path, map_location=device)["model"])
    else:
        torch.save({"model": model.state_dict()}, init_path)
    torch.save({"model": model.state_dict()}, os.path.join(run_dir, "init.pt"))
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=tc.betas)

    start = 0
    if resume_from:
        start = load_checkpoint(resume_from, model, opt, map_location=device)

    with open(os.path.join(run_dir, "run_info.json"), "w") as f:
        json.dump({"config": cfg.to_dict(), "config_hash": cfg.hash(), "env": env_info(device),
                   "n_params": sum(p.numel() for p in model.parameters())}, f, indent=2)

    xtr, ytr = data["train"]
    n_tr = len(xtr)
    cost = {"loss": tc.loss}
    teacher_logits = None
    if tc.loss == "kd":
        sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
        if tc.teacher_logits_path:
            # Pre-computed (possibly Fourier-filtered) teacher targets for the training rows, in training-row order.
            teacher_logits = torch.load(tc.teacher_logits_path, map_location=device)
            assert teacher_logits.shape == (n_tr, cfg.data.p), (teacher_logits.shape, n_tr)
            meta_path = tc.teacher_logits_path.replace(".pt", ".json")
            meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
            cost.update(teacher_inference_s=meta.get("build_s"), teacher_inference_flops=meta.get("build_flops"),
                        teacher_logits_path=tc.teacher_logits_path, target_variant=meta.get("variant"))
        else:
            teacher, tcfg = load_teacher(tc.teacher_run_dir, device)
            assert tcfg.data == cfg.data, "teacher and student must share the dataset split"
            sync(); t0 = time.perf_counter()
            with torch.no_grad():
                teacher_logits = teacher(xtr)  # cached once; teacher never runs again
            sync()
            cost.update(teacher_inference_s=time.perf_counter() - t0, teacher_inference_flops=forward_flops(teacher, n_tr))
            del teacher
        cost.update(teacher_train_flops=json.load(open(os.path.join(tc.teacher_run_dir, "summary.json")))["final"]["train_flops"],
                    kd_alpha=tc.kd_alpha, kd_temperature=tc.kd_temperature)
    bs = tc.batch_size or n_tr
    aux = None
    if tc.freq_lambda > 0:
        assert tc.loss == "kd" and tc.freq_aux_path and bs == n_tr, "frequency alignment needs full-batch KD and freq_aux_path"
        aux = torch.load(tc.freq_aux_path, map_location=device)
        aux = FreqAux(**{k: aux[k] for k in ("Phi", "C_T", "norm", "freqs")}).to(device)
        assert aux.Phi.shape[1] == n_tr and aux.C_T.shape[1] == cfg.data.p, (aux.Phi.shape, aux.C_T.shape)
        cost.update(freq_aux_path=tc.freq_aux_path, freq_lambda=tc.freq_lambda, freq_freqs=aux.freqs,
                    freq_flops_per_step=frequency_flops_per_step(aux.Phi.shape[0], n_tr, cfg.data.p),
                    freq_setup_flops=frequency_setup_flops(aux.Phi.shape[0], n_tr, cfg.data.p))
    nk_on = tc.nonkey_lambda > 0
    grid = tokens_all = rows_tr = None
    nk = None  # NonKeyPenalty once switched on
    nk_state = {"streak": 0, "last_dom": None, "last_n": None}
    if nk_on or tc.log_dominance:
        from .analysis.circuits import FourierGrid
        from .data import make_pairs
        assert resume_from is None, "the non-key switch state is not checkpointed"
        grid = FourierGrid(cfg.data.p, device)
        tokens_all = make_pairs(cfg.data.p)[0].to(device)
        rows_tr = xtr[:, 0].long() * cfg.data.p + xtr[:, 1].long()
    if nk_on:
        assert tc.loss == "kd" and bs == n_tr, "the non-key penalty needs full-batch KD"
        assert tc.nonkey_trigger in ("dominance", "step") and tc.nonkey_keys in ("own", "teacher")
        cost.update(nonkey_lambda=tc.nonkey_lambda, nonkey_trigger=tc.nonkey_trigger, nonkey_keys=tc.nonkey_keys,
                    nonkey_threshold=tc.nonkey_threshold, nonkey_switch_step=None, nonkey_freqs=None,
                    nonkey_check_flops=0.0, nonkey_penalty_flops=0.0)
        if tc.nonkey_keys == "teacher":
            from .analysis.circuits import grid_forward, neuron_frequency_stats, select_key_frequencies
            teacher, _ = load_teacher(tc.teacher_run_dir, device)
            _, tacts = grid_forward(teacher, tokens_all, want_acts=True)
            cost["nonkey_teacher_freqs"] = select_key_frequencies(neuron_frequency_stats(tacts, grid)[0])
            cost["nonkey_teacher_setup_flops"] = dominance_check_flops(teacher, cfg.data.p, 0, forward_flops)
            del teacher
    extra_flops = 0.0  # cumulative variable-cost FLOPs (dominance checks, penalty steps), included in train_flops
    ckpt_steps = set(log_spaced_steps(tc.steps, tc.ckpt_log_points, tc.ckpt_every))
    logger = MetricsLogger(run_dir)
    gen = torch.Generator(device=device).manual_seed(tc.seed)
    flops_per_step = 3 * forward_flops(model, bs) + (cost["freq_flops_per_step"] if aux is not None else 0)  # fwd + bwd ~ 3x fwd (+ auxiliary term)
    train_time = 0.0
    model.train()

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    def log_eval(step, ce_loss, kd=None, fl=None, nkl=None):
        # Eval time is excluded from elapsed training time.
        tr_loss, tr_acc = evaluate(model, xtr, ytr)
        va_loss, va_acc = evaluate(model, *data["val"])
        extra = {"freq_loss": fl} if aux is not None else {}
        if tc.log_dominance:
            S, dom, _ = own_key_dominance(model, tokens_all, grid)
            extra.update(own_dominance=dom, own_n_key=len(S))
        if nk_on:
            extra.update(nonkey_active=nk is not None, nonkey_loss=nkl, check_dominance=nk_state["last_dom"])
        logger.log({"step": step, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss,
                    "val_acc": va_acc, "ce_loss": tr_loss if ce_loss is None else ce_loss,
                    "kd_loss": 0.0 if kd is None else kd, **extra,
                    "elapsed_s": train_time, "train_flops": step * flops_per_step + extra_flops})

    def switch_on(step, freqs):
        nonlocal nk
        nk = NonKeyPenalty(grid, freqs, rows_tr).to(device)
        cost.update(nonkey_switch_step=step, nonkey_freqs=nk.freqs)

    if start == 0:
        log_eval(0, None)
        if 0 in ckpt_steps:
            save_checkpoint(run_dir, 0, model, opt, cfg, with_optimizer=True)

    ok_since = None
    for step in range(start + 1, tc.steps + 1):
        sync(); t0 = time.perf_counter()
        if nk_on and nk is None:  # decide (from the weights before this step) whether the penalty applies from now on
            if tc.nonkey_trigger == "step":
                if step - 1 >= tc.nonkey_switch_step:
                    S = cost["nonkey_teacher_freqs"] if tc.nonkey_keys == "teacher" else own_key_dominance(model, tokens_all, grid)[0]
                    if tc.nonkey_keys == "own":
                        f = dominance_check_flops(model, cfg.data.p, len(S), forward_flops)
                        extra_flops += f; cost["nonkey_check_flops"] += f
                    switch_on(step - 1, S)
            elif (step - 1) % tc.nonkey_check_every == 0:
                S, dom, _ = own_key_dominance(model, tokens_all, grid)
                f = dominance_check_flops(model, cfg.data.p, len(S), forward_flops)
                extra_flops += f; cost["nonkey_check_flops"] += f
                nk_state.update(last_dom=dom, last_n=len(S))
                nk_state["streak"] = nk_state["streak"] + 1 if dom >= tc.nonkey_threshold else 0
                if nk_state["streak"] >= tc.nonkey_sustain:
                    switch_on(step - 1, cost["nonkey_teacher_freqs"] if tc.nonkey_keys == "teacher" else S)
        nk_c = None
        if bs == n_tr:
            xb, yb = xtr, ytr
        else:
            idx = torch.randint(0, n_tr, (bs,), device=device, generator=gen)
            xb, yb = xtr[idx], ytr[idx]
        if tc.loss == "kd":
            tl = teacher_logits if bs == n_tr else teacher_logits[idx]
            lg = model(xb)
            loss, ce_c, kd_c = kd_loss(lg, tl, yb, tc.kd_alpha, tc.kd_temperature,
                                       teacher_temperature=tc.kd_teacher_temperature or None, kd_weight=tc.kd_weight)
            if aux is not None:
                fl_c = frequency_loss(lg, aux)
                loss = loss + tc.freq_lambda * fl_c
            if nk is not None:
                nk_c = nk(lg)
                if "nonkey_logit_grad_ratio" not in cost:  # diagnostic, once: |grad of the penalty| / |grad of KD| w.r.t. the logits
                    g_kd, = torch.autograd.grad(loss, lg, retain_graph=True)
                    g_nk, = torch.autograd.grad(tc.nonkey_lambda * nk_c, lg, retain_graph=True)
                    cost["nonkey_logit_grad_ratio"] = (g_nk.norm() / g_kd.norm().clamp_min(1e-30)).item()
                loss = loss + tc.nonkey_lambda * nk_c
                f = nk.flops(n_tr, cfg.data.p)
                extra_flops += f; cost["nonkey_penalty_flops"] += f
        else:
            loss = ce_c = ce_loss(model(xb), yb); kd_c = None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sync(); train_time += time.perf_counter() - t0

        dense = tc.eval_dense_until and step <= tc.eval_dense_until and step % tc.eval_dense_every == 0
        evaluated = step % tc.eval_every == 0 or dense or step in ckpt_steps or step == tc.steps
        if evaluated:
            log_eval(step, ce_c.item(), None if kd_c is None else kd_c.item(), None if aux is None else fl_c.item(),
                     None if nk_c is None else nk_c.item())
        stop = False
        if evaluated and tc.early_stop_after:
            ok_since = (ok_since if ok_since is not None else step) if logger.rows[-1]["val_acc"] >= tc.target_val_acc else None
            stop = ok_since is not None and step - ok_since >= 400 + tc.early_stop_after
        if step in ckpt_steps or stop:
            save_checkpoint(run_dir, step, model, opt, cfg, {"val_acc": logger.rows[-1]["val_acc"]},
                            with_optimizer=(step == tc.steps or stop))
        if stop:
            break

    logger.write_csv()
    steps = [r["step"] for r in logger.rows]
    conv = first_sustained_step(steps, [r["val_acc"] for r in logger.rows], tc.target_val_acc, tc.sustain_evals)
    summary = {"final": logger.rows[-1], "target_val_acc": tc.target_val_acc,
               "first_sustained_step": conv, "cost": cost, "horizon_steps": logger.rows[-1]["step"], "budget_steps": tc.steps,
               "stopped_early": logger.rows[-1]["step"] < tc.steps,
               "first_sustained_step_by_window": first_sustained_by_window(steps, [r["val_acc"] for r in logger.rows], tc.target_val_acc),
               "student_train_time_s": logger.rows[-1]["elapsed_s"],
               "student_train_flops": logger.rows[-1]["train_flops"],
               "reached_target": conv is not None}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return model, logger.rows, summary
