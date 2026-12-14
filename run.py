"""Generate trajectories, train SGF, and evaluate one seed."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Training seed for the first of the three runs on each benchmark.
SEEDS = dict(ami33=8300, ami49=9400, n50=10400, ibm01=11400,
             n100=12400, ibm06=13400, n200=14400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["toy", *SEEDS])
    parser.add_argument("--run", choices=range(3), type=int, default=0)
    parser.add_argument("--data", type=Path, help="YAL file or GSRC/IBM root directory")
    parser.add_argument("--device", help="cpu or cuda")
    args = parser.parse_args()
    name = args.benchmark
    toy = name == "toy"
    seed = SEEDS.get(name, 100) + 100 * args.run
    episodes = 2 if toy else 200
    epochs = {"toy": 1, "n50": 15, "ibm06": 5}.get(name, 10)
    horizon = 1 if toy else (20 if name in ("ami33", "ami49") else 15)
    out = ROOT / "runs" / name / f"run{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    if toy:
        data = ["--dataset", "yal", "--input", ROOT / "toy.yal", "--benchmark", "toy",
                "--scale", "1", "--no-partition"]
    elif name.startswith("ami"):
        data = ["--dataset", name, "--input", args.data or ROOT / f"{name}_yal_edit.txt"]
    elif name.startswith("ibm"):
        data = ["--dataset", "ibm", "--benchmark", name,
                "--ibm-dir", args.data or ROOT / "ibmISPD02Bench_LEFDEF"]
    else:
        data = ["--dataset", name, "--gsrc-dir", args.data or ROOT / "GSRC"]
    data += ["--grid-size", "32" if toy else "64", "--layers", "2"]
    device = ["--device", args.device] if args.device else []

    def run(script, *options):
        cmd = [sys.executable, "-u", ROOT / "sgf" / script, *data, *options]
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "2")
        subprocess.run(list(map(str, cmd)), check=True, env=env)

    traj = out / f"random_len_{episodes}_.pkl"
    model = out / "sgf.pt"
    run("generate_fp_traj.py", "--episodes", episodes, "--seed", seed + 25,
        "--compute-rtg", "--save-name", "random", "--out-dir", out,
        "--resume", "--save-every", 10, "--summary-json", out / "generation.json",
        "--progress-jsonl", out / "progress.jsonl")
    run("train_floorplanners.py", "--trajectory", traj, "--seed", seed,
        "--epochs", epochs, "--schedule-epochs", horizon, "--batch-size", 2 if toy else 8, "--learning-rate", 5e-4,
        "--critic-learning-rate", 5e-3, "--k-nearest", 16, "--checkpoint", model,
        "--summary-json", out / "training.json", "--training-checkpoint-dir", out / "checkpoints",
        "--resume", "--checkpoint-every", 1, "--checkpoint-keep-latest-only", *device)
    run("evaluate_floorplanners.py", "--checkpoint", model, "--seeds", args.run,
        "--seed-for-init", args.run, "--k-nearest", 16, "--sgf-prompt-trajectory", traj,
        "--sgf-prompt-wire-sigma-mult", 3, "--sgf-prompt-zero-thermal",
        "--out-csv", out / "eval.csv", "--out-json", out / "eval.json",
        "--render-floorplans", "--floorplan-dir", out / "plots", *device)
    with (out / "eval.csv").open(encoding="utf-8-sig") as stream:
        row = next(csv.DictReader(stream))
    if row["status"] != "evaluated" or float(row["overlap_area"]) != 0:
        raise SystemExit(f"Check placement in {out / 'eval.csv'}")
    print(f"Placed {row['num_placed']} modules with zero overlap. Results in {out}")


if __name__ == "__main__":
    main()
