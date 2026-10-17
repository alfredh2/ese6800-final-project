import torch
from src.checkpointing import load_checkpoint, log_spaced_steps, save_checkpoint
from src.config import Config
from src.metrics import first_sustained_step
from src.model import build_model


def test_first_sustained_step():
    assert first_sustained_step([0, 1, 2, 3, 4], [0, .96, .5, .96, .97], .95, 2) == 3
    assert first_sustained_step([0, 1, 2], [0, .5, .9], .95, 1) is None


def test_log_spaced_steps():
    s = log_spaced_steps(1000, 20, regular_every=500)
    assert s[0] == 0 and s[-1] == 1000 and 500 in s and s == sorted(set(s))


def test_checkpoint_roundtrip(tmp_path):
    cfg = Config()
    m = build_model(cfg.model, 113)
    opt = torch.optim.AdamW(m.parameters())
    path = save_checkpoint(str(tmp_path), 7, m, opt, cfg, with_optimizer=True)
    m2 = build_model(cfg.model.__class__(init_seed=99), 113)
    assert load_checkpoint(path, m2, torch.optim.AdamW(m2.parameters())) == 7
    assert all(torch.equal(a, b) for a, b in zip(m.parameters(), m2.parameters()))
