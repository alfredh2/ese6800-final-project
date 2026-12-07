"""Train one modular-addition model: a teacher, or a student (supervised, or distilled from --teacher_model).

  python modular_addition/train.py --role teacher --seed 0 --out results/modular_addition/teacher_seed0
  python modular_addition/train.py --role student --seed 100 --split_seed 0 --out results/modular_addition/students/t0_s100_supervised
  python modular_addition/train.py --role student --seed 100 --teacher_model results/modular_addition/teacher_seed0 \
      --temperature 8 --freq_loss key --out results/modular_addition/students/t0_s100_kd_T8_key

--seed           initialization seed (teachers: also the data split)
--split_seed     data split of a supervised student: that of the teacher it is compared with (teacher seed)
--teacher_model  knowledge distillation from that teacher's final checkpoint, on its data split. The teacher's logits on
                 the training pairs are computed once and cached.
--temperature    KD temperature T (default 2) ...
--teacher_temperature  ... and a different temperature for the teacher's softmax only (teacher-only softening)
--freq_loss      add lambda * L_freq to the KD loss: the squared error of the student's logit components at a set of
                 Fourier frequencies relative to the teacher's (src/freq_loss.py). `key`: the teacher's key frequencies,
                 lambda = --freq_lambda (100). `random`: an equally large random set of non-key frequencies (seeded by
                 the teacher and student seeds), with lambda scaled so that the loss's initial parameter-gradient norm
                 equals the key loss's.
Hyperparameters are in modular_addition/configs/{teacher,student}.yaml. The run directory gets metrics.jsonl,
checkpoints/, split.npz, run_info.json and summary.json."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from src.analysis.circuits import FourierGrid, key_frequencies
from src.config import load_config
from src.data import build_dataset
from src.freq_loss import build_aux, frequency_loss, random_nonkey_set
from src.model import build_model
from src.train import load_teacher, train

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")


def build_config(role, seed, out, split_seed=None, teacher_model=None, temperature=2.0, teacher_temperature=None):
    if role == "teacher":
        split_seed = seed
    elif teacher_model:
        split_seed = json.load(open(os.path.join(teacher_model, "run_info.json")))["config"]["data"]["split_seed"]
    assert split_seed is not None, "a supervised student needs --split_seed"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ov = [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={split_seed}", f"train.run_dir={out}",
          f"train.device={device}"]
    if teacher_model:
        ov += ["train.loss=kd", f"train.teacher_run_dir={teacher_model}", f"train.kd_temperature={temperature}",
               f"train.kd_teacher_temperature={teacher_temperature or 0.0}"]
    return load_config(os.path.join(CONFIGS, f"{role}.yaml"), ov)


def add_frequency_loss(cfg, kind, lam):
    """Cache the frequency-loss targets in the run directory and set cfg.train.freq_aux_path / freq_lambda."""
    dev, p = cfg.train.device, cfg.data.p
    data, _ = build_dataset(cfg.data, dev)
    xtr = data["train"][0]
    teacher, tcfg = load_teacher(cfg.train.teacher_run_dir, dev)
    with torch.no_grad():
        tl = teacher(xtr)                     # the same teacher logits train() caches
    grid = FourierGrid(p, dev)
    key = key_frequencies(teacher, p)
    aux = build_aux(grid, key, xtr, tl)
    if kind == "random":
        rand = random_nonkey_set(key, p, seed=5000 + 1000 * tcfg.data.split_seed + cfg.model.init_seed)
        raux = build_aux(grid, rand, xtr, tl, norm=aux.norm)
        model = build_model(cfg.model, p).to(dev)   # the student's initialization

        def grad_norm(a):
            g = torch.autograd.grad(frequency_loss(model(xtr), a), list(model.parameters()))
            return float(torch.cat([x.reshape(-1).double() for x in g]).norm())
        lam, aux = lam * grad_norm(aux) / grad_norm(raux), raux
    os.makedirs(cfg.train.run_dir, exist_ok=True)
    path = os.path.join(cfg.train.run_dir, "freq_aux.pt")
    torch.save(dict(Phi=aux.Phi.cpu(), C_T=aux.C_T.cpu(), norm=aux.norm, freqs=aux.freqs), path)
    cfg.train.freq_aux_path, cfg.train.freq_lambda = path, lam
    print(f"frequency loss on {aux.freqs} (teacher key frequencies {key}), lambda {lam:.4g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["teacher", "student"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--split_seed", type=int, default=None)
    ap.add_argument("--teacher_model", default=None, help="teacher run directory: train by knowledge distillation")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--teacher_temperature", type=float, default=None)
    ap.add_argument("--freq_loss", choices=["key", "random"], default=None)
    ap.add_argument("--freq_lambda", type=float, default=100.0)
    a = ap.parse_args()
    cfg = build_config(a.role, a.seed, a.out, a.split_seed, a.teacher_model, a.temperature, a.teacher_temperature)
    if a.freq_loss:
        assert a.teacher_model, "--freq_loss needs --teacher_model"
        add_frequency_loss(cfg, a.freq_loss, a.freq_lambda)
    _, rows, summary = train(cfg)
    print(json.dumps({"final_val_acc": rows[-1]["val_acc"], "converged_at": summary["first_sustained_step_by_window"],
                      "train_time_s": summary["student_train_time_s"]}, indent=1))
