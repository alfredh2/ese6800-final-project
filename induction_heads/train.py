"""Train one two-layer attention-only transformer on the text corpus: the teacher, or a student.

  python induction_heads/train.py --role teacher --seed 0 --out results/induction_heads/teacher
  python induction_heads/train.py --role student --seed 0 --out results/induction_heads/students/ce_seed0
  python induction_heads/train.py --role student --seed 0 --teacher_model results/induction_heads/teacher \
      --out results/induction_heads/students/kd_seed0
  python induction_heads/train.py --role student --seed 0 --schedule results/induction_heads/passage_scores.npz \
      --out results/induction_heads/students/ce_schedule_seed0

--teacher_model  knowledge distillation from that run's final checkpoint (alpha 0.5, temperature 2; the teacher runs
                 live on every batch)
--schedule       circuit-importance data schedule: half of every batch is drawn from the top 10% of the passages scored
                 by score_passages.py, until the student's own prefix-matching score reaches 0.3 (at most 6,000 steps);
                 then normal data
--seed           sets the initialization and the data order. Students of the same seed share both across all arms.
                 The teacher's initialization seed is 1000 + seed.
Hyperparameters are in induction_heads/configs/{teacher,student}.yaml. The run directory gets metrics.jsonl (training
curves and progress measures), checkpoints/, run_info.json and summary.json."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.seq_train import load_seq_config, train_seq

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
SCHEDULE = ["train.priority_key=B", "train.priority_top=0.1", "train.priority_frac=0.5",
            "train.priority_stop_metric=max_induction_l1plus", "train.priority_stop_value=0.3", "train.priority_until=6000"]


def build_config(role, seed, out, teacher_model=None, schedule=None, corpus=None, steps=None):
    ov = [f"train.run_dir={out}", f"train.seed={seed}", f"train.data_seed={seed}",
          f"model.init_seed={1000 + seed if role == 'teacher' else seed}"]
    if corpus:
        ov += [f"data.text_dir={corpus}", f"data.vocab={json.load(open(os.path.join(corpus, 'meta.json')))['vocab']}"]
    if teacher_model:
        ov += ["train.loss=kd", f"train.teacher_dir={teacher_model}"]
    if schedule:
        ov += [f"train.priority_file={schedule}"] + SCHEDULE
    if steps:
        ov.append(f"train.steps={steps}")
    return load_seq_config(os.path.join(CONFIGS, f"{role}.yaml"), ov)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["teacher", "student"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--teacher_model", default=None, help="teacher run directory: train by knowledge distillation")
    ap.add_argument("--schedule", default=None, help="passage scores from score_passages.py: circuit-importance schedule")
    ap.add_argument("--corpus", default=None, help="tokenized corpus directory (default: the config's TinyStories + FineWeb mix)")
    ap.add_argument("--steps", type=int, default=None, help="override the number of training steps")
    a = ap.parse_args()
    cfg = build_config(a.role, a.seed, a.out, a.teacher_model, a.schedule, a.corpus, a.steps)
    _, rows, summary = train_seq(cfg)
    print(json.dumps({"final_text_loss": rows[-1].get("text_loss"), "max_prefix_matching": rows[-1].get("max_induction_l1plus"),
                      "train_time_s": summary["cost"]["student_train_time_s"]}, indent=1))
