"""Reproduce every modular-addition result of the report (Figs. 1 and 4 and the numbers in section 3.1).

  python modular_addition/run.py                     # the seeds of the report
  python modular_addition/run.py --student_seeds 100 101 --freq_pairs 0:100

Everything goes to results/modular_addition/:
  teacher_seed<t>                     train.py --role teacher, for each --teacher_seeds (A, B, C in our notes = 0, 1, 2)
  students/t<t>_s<s>_supervised       for each teacher and --student_seeds: a supervised student on the teacher's data
  students/t<t>_s<s>_kd                 split and a KD student (T = 2), from the same initialization
  students/t<t>_s<s>_{kd_T8,teacher_only,kd_T8_key,kd_T8_random}
                                      for each --freq_pairs teacher:student: KD with T = 8, teacher-only softening
                                      (T_s = 2, T_t = 16), and T = 8 KD plus the key- or random-frequency loss
  analysis.json, figures/             analyze.py, figures.py
Finished runs are skipped. A run takes about a minute on one RTX 5090 (all of it: ~1.5 h)."""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "results/modular_addition"


def step(script, *args, done=None):
    if done and os.path.exists(done):
        print("done:", done)
        return
    cmd = [sys.executable, os.path.join(HERE, script), *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def student(t, s, cond, *args):
    run = f"{OUT}/students/t{t}_s{s}_{cond}"
    step("train.py", "--role", "student", "--seed", s, "--out", run, *args, done=f"{run}/summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher_seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--student_seeds", type=int, nargs="*", default=list(range(100, 110)))
    ap.add_argument("--freq_pairs", nargs="*", default=["0:100", "0:104", "0:103", "1:102", "2:105"],
                    help="teacher_seed:student_seed pairs of Fig. 4")
    a = ap.parse_args()
    teacher = lambda t: f"{OUT}/teacher_seed{t}"
    for t in a.teacher_seeds:
        step("train.py", "--role", "teacher", "--seed", t, "--out", teacher(t), done=f"{teacher(t)}/summary.json")
    for t in a.teacher_seeds:
        for s in a.student_seeds:
            student(t, s, "supervised", "--split_seed", t)
            student(t, s, "kd", "--teacher_model", teacher(t), "--temperature", 2)
    for pair in a.freq_pairs:
        t, s = map(int, pair.split(":"))
        kd = ["--teacher_model", teacher(t)]
        student(t, s, "kd_T8", *kd, "--temperature", 8)
        student(t, s, "teacher_only", *kd, "--temperature", 2, "--teacher_temperature", 16)
        student(t, s, "kd_T8_key", *kd, "--temperature", 8, "--freq_loss", "key")
        student(t, s, "kd_T8_random", *kd, "--temperature", 8, "--freq_loss", "random")
    step("analyze.py")
    step("figures.py", "--analysis", f"{OUT}/analysis.json", "--out", f"{OUT}/figures")
