# ssc-td
Code for Successor-Error Amplification in Temporal-Difference Learning (ICLR 2027)

# Successor-Error Amplification in Temporal-Difference Learning

Shayan Karimi, Richard S. Sutton, and Arsalan Sharifnassab · ICLR 2027

This repository contains the experimental code for Sections 6.1–6.3 of the paper. We study how TD updates affect predictions at successor states and evaluate fixed and adaptive Successor-Shift-Controlled TD (SSC-TD).

## Quick start

After extracting the supplementary materials, open the folder containing `Effect_EXP_6_1/` and `RING_EXP_6_2/`. Run these commands with Python 3.11.

```bash
python -m pip install numpy matplotlib gymnasium scipy Pillow
python Effect_EXP_6_1/mountaincar_section_6_1_final_axis10_final.py
python Effect_EXP_6_1/cartpole_section_6_1_final_axis10_final.py
python RING_EXP_6_2/circular_experiment_section6_2_updated.py
```

Section 6.1 measures successor-error amplification in Mountain Car and CartPole. Section 6.2 compares three initial error patterns on a 20-state cycle.

## Atari Prediction Benchmark

Section 6.3 evaluates prediction on 56 Atari games. The original Atari experiments are packaged in two archives.

- `20runs_Experiment_Codes.zip` contains the streaming experiments and analysis scripts.
- `ICLR_Main_Experiments_Minibatch_Uni_Sampling.zip` contains the single-transition and minibatch replay experiments, including saved results.

For a single streaming run, extract `20runs_Experiment_Codes.zip` and open the folder containing `paper_run_atari.py`. Place a 210,000-observation [Atari Prediction Benchmark](https://github.com/kjaved0/atari-prediction-benchmark) trajectory in that folder as `Pong.npz`. This example uses a Gaussian initialization with standard deviation 0.01.

```bash
python paper_run_atari.py --dataset Pong.npz --game Pong --seed 202700 --init-std 0.01 --output-dir runs/Pong/seed_202700
```

For replay instructions, see `Uniform_sampling.md` and `Minibatch_sampling_100K.md` in the respective experiment folders. The uniform sampling setup script refers to its guide by the original name `README.md`. Plot settings are in `Uniform_plotting.md`.

The Atari trajectories, ROMs and cluster-specific `config.env` are external. The Slurm launchers also expect a local `paper_game_order.txt`. The supplied replay manifests list the games and seeds.
