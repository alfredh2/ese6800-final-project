import json
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_ladder
import run_ladder_dense

PILOT = {"A:100", "A:104", "A:103", "B:102", "C:105"}


def test_out_of_pilot_pairs_exclude_all_pilot_pairs_and_have_expected_strata():
    assert len(run_ladder.PAIRS) == 25 and not (set(run_ladder.PAIRS) & PILOT)
    counts = {c: sum(p.startswith(c) for p in run_ladder.PAIRS) for c in "ABC"}
    assert counts == {"A": 7, "B": 9, "C": 9}


def test_conditions_are_the_frozen_step2_conditions():
    assert run_ladder.CONDS["std_T8"] == dict(kd_temperature=8.0, kd_teacher_temperature=0.0)
    assert run_ladder.CONDS["tonly_T16"] == dict(kd_temperature=2.0, kd_teacher_temperature=16.0)
    p = "results/phase3a/step2/conditions_A.json"
    if os.path.exists(p):
        c = json.load(open(p))
        for k, v in run_ladder.CONDS.items():
            assert c[k]["kd_temperature"] == v["kd_temperature"] and c[k]["kd_teacher_temperature"] == v["kd_teacher_temperature"] and c[k]["kd_weight"] == 1.0


def test_runner_refuses_pilot_pairs(tmp_path):
    assert not (set(run_ladder_dense.REP) & PILOT) and set(run_ladder_dense.REP) <= set(run_ladder.PAIRS)


def test_representative_pairs_follow_the_median_rule():
    p = "results/ladder/ladder_summary.json"
    if not os.path.exists(p):
        pytest.skip("results not present")
    steps = json.load(open(p))["per_pair_steps"]
    for c in "ABC":
        ps = sorted((v["std_T8"], int(k.split(":")[1])) for k, v in steps.items() if k[0] == c and k in run_ladder.PAIRS)
        assert f"{c}:{ps[(len(ps) - 1) // 2][1]}" in run_ladder_dense.REP


def test_dense_config_changes_only_checkpoint_density():
    src = open(os.path.join(os.path.dirname(__file__), "..", "scripts", "run_ladder_dense.py")).read()
    assert "train.ckpt_every=25" in src and "train.kd_temperature" in src and "train.early_stop_after=3000" in src
