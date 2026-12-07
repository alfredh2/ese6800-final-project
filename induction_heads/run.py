"""Reproduce every induction-head result of the report (Figs. 2, 3, 5, 6, 7 and the numbers in section 3.2).

  python induction_heads/run.py                       # the seeds of the report
  python induction_heads/run.py --ce_seeds 0 1 2 3 4  # more seeds

Everything goes to results/induction_heads/:
  corpora/              prep_data.py: TinyStories + FineWeb training mix, held-out domains (5.5 GB; needs internet)
  teacher/              train.py --role teacher (d_model 512, 22,500 steps)
  passage_scores.npz    score_passages.py: circuit importance of 200,000 training passages, for the schedule
  attribution.{npz,json} score_passages.py --formation: Fig. 3
  students/             train.py --role student (d_model 256, 20,000 steps): ce_seed<s> and ce_schedule_seed<s> for
                        each --ce_seeds, kd_seed<s> and kd_schedule_seed<s> for each --kd_seeds
  heldout_eval.jsonl    evaluate.py: Fig. 6
  figures/              figures.py
Every step is skipped when its output exists, so an interrupted run.py continues where it stopped (an unfinished
training run restarts from its beginning). Times on one Quadro RTX 6000: teacher 1.2 h, CE students 0.8 h each, KD
students 1.8 h each, passage scoring 10 min, plus evaluation overhead.
--tinystories_teacher also trains the TinyStories-only teacher of report section 2.2 (8,192-token vocabulary, 51,000
steps; no induction head forms): results/induction_heads/teacher_tinystories."""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "results/induction_heads"


def step(script, *args, done=None):
    if done and os.path.exists(done):
        print("done:", done)
        return
    cmd = [sys.executable, os.path.join(HERE, script), *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher_seed", type=int, default=0)
    ap.add_argument("--ce_seeds", type=int, nargs="*", default=[0, 1, 2], help="seeds of the CE and CE + schedule students")
    ap.add_argument("--kd_seeds", type=int, nargs="*", default=[0, 1], help="seeds of the KD and KD + schedule students")
    ap.add_argument("--tinystories_teacher", action="store_true")
    a = ap.parse_args()
    corpora, teacher = f"{OUT}/corpora", f"{OUT}/teacher"
    step("prep_data.py", "--out", corpora, *(["--tinystories_8k"] if a.tinystories_teacher else []))
    step("train.py", "--role", "teacher", "--seed", a.teacher_seed, "--out", teacher, done=f"{teacher}/summary.json")
    scores = f"{OUT}/passage_scores.npz"
    step("score_passages.py", "--teacher", teacher, "--out", scores, done=scores)
    step("score_passages.py", "--teacher", teacher, "--formation", "--out", f"{OUT}/attribution.npz",
         done=f"{OUT}/attribution.npz")
    students = []
    for arm, seeds, extra in (("ce", a.ce_seeds, []), ("ce_schedule", a.ce_seeds, ["--schedule", scores]),
                              ("kd", a.kd_seeds, ["--teacher_model", teacher]),
                              ("kd_schedule", a.kd_seeds, ["--teacher_model", teacher, "--schedule", scores])):
        for s in seeds:
            run = f"{OUT}/students/{arm}_seed{s}"
            step("train.py", "--role", "student", "--seed", s, "--out", run, *extra, done=f"{run}/summary.json")
            students.append(run)
    step("evaluate.py", teacher, *students, "--heldout", f"{corpora}/heldout", "--out", f"{OUT}/heldout_eval.jsonl")
    if a.tinystories_teacher:
        run = f"{OUT}/teacher_tinystories"
        step("train.py", "--role", "teacher", "--seed", a.teacher_seed, "--corpus", f"{corpora}/tinystories_8k",
             "--steps", 51000, "--out", run, done=f"{run}/summary.json")
    step("figures.py", "--root", OUT, "--out", f"{OUT}/figures")
