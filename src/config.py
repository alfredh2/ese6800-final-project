"""Dataclass configs, loadable from YAML with dotted CLI overrides."""
from dataclasses import dataclass, field, asdict
import hashlib
import json
import yaml


@dataclass
class DataConfig:
    p: int = 113
    train_frac: float = 0.3
    val_frac: float = 0.1  # remainder is test
    split_seed: int = 0


@dataclass
class ModelConfig:
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    n_layers: int = 1
    init_seed: int = 0


@dataclass
class TrainConfig:
    seed: int = 0
    lr: float = 1e-3
    weight_decay: float = 1.0
    betas: tuple = (0.9, 0.98)
    steps: int = 40000
    batch_size: int = 0  # 0 = full batch over the training split
    eval_every: int = 100
    ckpt_log_points: int = 60  # log-spaced checkpoints
    ckpt_every: int = 0  # additional regular checkpoints (0 = off)
    target_val_acc: float = 0.95
    sustain_evals: int = 5  # consecutive evals at/above target
    device: str = "cuda"
    run_dir: str = "results/teacher"
    init_path: str = ""  # if set: load initial weights from here (created if missing)
    loss: str = "ce"  # "ce" or "kd"
    kd_alpha: float = 0.5
    kd_temperature: float = 2.0
    teacher_run_dir: str = "results/teacher"  # used when loss == "kd"
    kd_teacher_temperature: float = 0.0  # 0 -> same as kd_temperature (conventional KD); >0 softens only the teacher side
    kd_weight: float = 1.0  # multiplier on the KD term (gradient-scale control); 1 -> conventional alpha * T^2
    eval_dense_until: int = 0  # evaluate every eval_dense_every steps up to this step (dense early resolution)
    eval_dense_every: int = 25
    early_stop_after: int = 0  # >0: stop this many steps after the 95% target has been held for 400 steps (horizon recorded)
    freq_aux_path: str = ""  # if set: torch file with a FreqAux (src/freq_loss.py) for the training rows; needs freq_lambda > 0
    freq_lambda: float = 0.0  # weight of the teacher-frequency alignment loss added to the KD loss (0 = off)
    teacher_logits_path: str = ""  # if set (loss == "kd"): frozen target logits for the training rows, loaded instead of running the teacher
    # Non-key logit penalty (src/nonkey.py; full-batch KD only): loss += nonkey_lambda * L_nonkey(key set) once switched on.
    nonkey_lambda: float = 0.0  # 0 = off
    nonkey_trigger: str = "dominance"  # "dominance": own key-frequency dominance >= nonkey_threshold; "step": at nonkey_switch_step
    nonkey_threshold: float = 0.9  # dominance threshold (protocol 'dominate' = 0.90)
    nonkey_sustain: int = 1  # consecutive checks at/above the threshold before switching on
    nonkey_check_every: int = 25  # dominance check interval in steps (training cost, counted in train_flops)
    nonkey_switch_step: int = 0  # trigger "step": switch on at this step (0 = from the start)
    nonkey_keys: str = "own"  # key set of the penalty: "own" (student's own set at the switch, then frozen) or "teacher"
    log_dominance: bool = False  # log the student's own key set size and dominance at every evaluation (eval cost, not charged)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return asdict(self)

    def hash(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def load_config(path, overrides=()):
    """Load YAML, then apply overrides like 'train.steps=2000'."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    for o in overrides:
        key, val = o.split("=", 1)
        sec, name = key.split(".")
        raw.setdefault(sec, {})[name] = yaml.safe_load(val)
    cfg = Config(
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
    )
    cfg.train.betas = tuple(cfg.train.betas)
    return cfg
