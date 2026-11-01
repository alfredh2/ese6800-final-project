import inspect
import json
from src.analysis import circuits, protocol
from src.analysis.protocol import PROTOCOL


def test_frozen_label_defaults_match_protocol():
    d = {k: v.default for k, v in inspect.signature(circuits.circuit_status).parameters.items() if v.default is not inspect._empty}
    L = PROTOCOL["label_rules"]
    assert (d["max_key"], d["min_spec"], d["drop"], d["rand_drop"]) == (L["max_key"], L["min_specialized_neurons"],
                                                                      L["min_abs_drop_when_key_removed"], L["max_abs_drop_random_controls"])
    assert inspect.signature(circuits.progress_metrics).parameters["spec_threshold"].default == PROTOCOL["key_frequency_selection"]["specialized_neuron_fraction"]
    assert inspect.signature(circuits.milestones).parameters["sustain"].default == PROTOCOL["milestones"]["sustain_checkpoints"]


def _rows(**over):
    rows = []
    for i in range(30):
        r = dict(step=i, key_logit_energy_frac=0.0, full_train_acc=1.0, excluded_train_acc=1.0, restricted_val_acc=0.0,
                 restricted_rand_val_acc=0.0, full_val_acc=0.0, embabl_key_train_acc=1.0, embabl_rand_train_acc=1.0)
        r.update({k: (v(i) if callable(v) else v) for k, v in over.items()})
        rows.append(r)
    return rows


def test_frozen_milestone_thresholds_at_boundaries():
    M = PROTOCOL["milestones"]
    f = lambda key, val, n=4, **kw: circuits.milestones(_rows(**{key: val}, **kw), n_key=n)
    # exact boundary values count; just below do not
    assert f("key_logit_energy_frac", M["dominate_energy"])["dominate"] == 0
    assert f("key_logit_energy_frac", M["dominate_energy"] - 1e-6)["dominate"] is None
    assert f("full_val_acc", M["generalize_val_acc"])["generalize"] == 0
    assert f("full_val_acc", M["generalize_val_acc"] - 1e-6)["generalize"] is None
    assert f("restricted_val_acc", M["sufficient_restricted_val_acc"])["sufficient"] == 0
    assert f("restricted_val_acc", 0.95, restricted_rand_val_acc=M["sufficient_random_control_max"])["sufficient"] == 0
    assert f("restricted_val_acc", 0.95, restricted_rand_val_acc=M["sufficient_random_control_max"] + 1e-6)["sufficient"] is None
    # detect: max(0.25, 3 n/56): n=4 -> 0.25 ; n=27 -> 0.5
    assert f("key_logit_energy_frac", M["detect_min_energy"], n=4)["detect"] == 0
    assert f("key_logit_energy_frac", 0.4, n=27)["detect"] is None
    assert f("key_logit_energy_frac", 3 * 27 / 56, n=27)["detect"] == 0
    # dependence: excluded train acc <= 0.5 * train acc once the model fits (>= 0.9)
    assert f("excluded_train_acc", M["dependence_ratio"])["dependence"] == 0
    assert f("excluded_train_acc", M["dependence_ratio"] + 1e-6)["dependence"] is None
    assert f("excluded_train_acc", 0.0, full_train_acc=M["fit_train_acc"] - 1e-6)["dependence"] is None
    assert f("excluded_train_acc", 0.0, full_train_acc=M["fit_train_acc"])["dependence"] == 0


def test_protocol_hash_is_stable_and_serializable():
    assert protocol.protocol_hash() == protocol.protocol_hash() and len(protocol.protocol_hash()) == 12
    json.dumps(PROTOCOL)
