"""Frozen Phase-2 analysis protocol (v1). Thresholds were fixed on Teacher A (Step 3) and revised once after the
five-pair pilot (Step 4); they are PILOT-INFORMED, not independently preregistered. They must not change after the
remaining student runs are analysed; any alternative values belong in a clearly separate sensitivity analysis.
tests/test_protocol.py checks that the code defaults still equal these values."""
import hashlib
import json

PROTOCOL = {
    "version": "phase2-v1",
    "status": "pilot-informed (Teacher A + five-pair pilot); frozen before the other 25 pairs were analysed",
    "population": 56,                      # frequencies 1..(p-1)/2 for p = 113
    "key_frequency_selection": {"rule": "reference MLP-activation rule, final checkpoint", "min_neurons": 1,
                                "specialized_neuron_fraction": 0.85},
    "label_rules": {"generalized_val_acc": 0.95, "max_key": 12, "min_specialized_neurons": 0.25,
                    "min_abs_drop_when_key_removed": 0.5, "max_abs_drop_random_controls": 0.1},
    "milestones": {"sustain_checkpoints": 5, "detect_min_energy": 0.25, "detect_chance_multiple": 3.0,
                   "dominate_energy": 0.90, "fit_train_acc": 0.9, "dependence_ratio": 0.5,
                   "dependence_emb_random_keep": 0.75, "sufficient_restricted_val_acc": 0.95,
                   "sufficient_random_control_max": 0.5, "generalize_val_acc": 0.95},
    "controls": {"final_random_sets": 100, "final_seed": 0, "trajectory_random_sets": 5, "trajectory_seed": 123},
    "budget_cap_steps": 30000,
    "data_use": "train/val rows only; test split never read for selection or thresholds",
}


def protocol_hash():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:12]
