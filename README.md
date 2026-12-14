# Spatial Generalization for Floorplanning (SGF)

Implementation of **Addressing Large Action Spaces in 3D Floorplanning via Spatial Generalization**, presented at ICCD 2026.

SGF learns from random legal placements. The actor proposes a continuous location on a multilayer canvas. For each of the nearest legal placements, the critic predicts the remaining return after that action. SGF selects the candidate whose prediction best matches the target return after subtracting the candidate's immediate reward.

## Run a small example

Use Python 3.12 in a fresh environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python run.py toy --device cpu
```

The included six-module netlist exercises trajectory generation, training, checkpoint loading, placement and rendering. It uses two trajectories and one epoch on a 32 × 32 × 2 canvas. The runner checks that every module was placed with zero overlap. Inspect `runs/toy/run0/eval.csv` for metrics and `runs/toy/run0/plots/` for the floorplan.

## Run a benchmark

Supply your own benchmark data. The repository contains the SGF implementation and a synthetic example. It omits third-party benchmark data, trained weights and competing methods.

```sh
python run.py ami33 --data path/to/ami33_yal_edit.txt --run 0
python run.py n100 --data path/to/GSRC --run 0
python run.py ibm06 --data path/to/ibmISPD02Bench_LEFDEF --run 0
```

- For ami33 and ami49, pass the YAL file. The parser uses the SGF axis convention and reads the parent network and terminal pins.
- For GSRC, pass the directory containing e.g. `n100.blocks`, `n100.nets` and `n100.pl`. The reader also accepts an appended `.txt` extension.
- For IBM, pass the parent directory containing e.g. `ibm06/ibm06.lef` and `ibm06/ibm06.def`.

Use `--run 0`, `--run 1` and `--run 2` for the three runs. Each run generates 200 random trajectories on a 64 × 64 × 2 canvas and trains with batch size 8. Actor and critic use AdamW with peak learning rates of 0.0005 and 0.005. Evaluation scores up to 16 nearby legal actions.

| Benchmark | Evaluated epoch | Learning-rate schedule (epochs) |
| --- | ---: | ---: |
| ami33, ami49 | 10 | 20 |
| n50 | 15 | 15 |
| n100, n200, ibm01 | 10 | 15 |
| ibm06 | 5 | 15 |

Training stops at the reported checkpoint. The longer schedule preserves the warmup and cosine decay used before that checkpoint in the original training runs. Seeds and prompt settings are in [run.py](run.py). Hardware, library versions and input preprocessing can affect numerical results.

Outputs are grouped under `runs/<benchmark>/run<index>/`. Rerunning the same command reuses saved trajectories and resumes training or loads the completed model. Use a fresh output directory when changing inputs or settings. Only load trusted trajectories and checkpoints because they use Python pickle serialization.

## Code guide

- [Netlist parsing](sgf/netlist_to_graph.py) and [placement environment](sgf/fp_env.py) construct the graph, compute legal actions and measure wirelength and congestion.
- [Trajectory generation](sgf/generate_fp_traj.py) samples random legal actions and computes returns to go.
- [SGF](sgf/floorplanners.py) contains the graph and grid encoders, autoregressive actor and critic, training losses and candidate selection.
- [Training](sgf/train_floorplanners.py), [checkpointing](sgf/training_checkpoints.py) and [evaluation](sgf/evaluate_floorplanners.py) support separate runs. Use `--help` on each command-line script to see its options.

Released under the [MIT License](LICENSE).
