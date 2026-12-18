# ssc-td
Code for Successor-Error Amplification in Temporal-Difference Learning (ICLR 2027)

# Successor-Error Amplification in Temporal-Difference Learning

Shayan Karimi, Richard S. Sutton, and Arsalan Sharifnassab · ICLR 2027

A temporal-difference update can change the prediction at the successor state used in its own bootstrap target. We study when this change helps or harms prediction and evaluate fixed and adaptive Successor-Shift-Controlled TD (SSC-TD).

## Experiments

Each archive corresponds to one section of the paper. Download and extract the experiment of interest.

| Section | Experiment | Files |
| --- | --- | --- |
| 6.1 | Successor-error amplification in Mountain Car and CartPole | [Classic control](./6.1-classic-control.zip) |
| 6.2 | Aligned, alternating, and mixed initial errors on a 20-state cycle | [Circular MDP](./6.2-circular-mdp.zip) |
| 6.3 | Streaming prediction and uniform replay on 56 Atari games | [Atari prediction](./6.3-atari-prediction.zip) |

## Quick start

With Python 3.11, install the dependencies and run the commands for the extracted experiment from the directory containing its folder.

```bash
python -m pip install numpy matplotlib gymnasium scipy Pillow

# Section 6.1
python 6.1-classic-control/mountaincar_section_6_1_final_axis10_final.py
python 6.1-classic-control/cartpole_section_6_1_final_axis10_final.py

# Section 6.2
python 6.2-circular-mdp/circular_experiment_section6_2_updated.py
```

Section 6.1 includes the main plots and training histories. Additional plots are stored in `supplementary-figures.tar.xz`. To unpack them, run `tar -xf supplementary-figures.tar.xz` inside the experiment folder.

## Atari prediction

Section 6.3 contains two original experiment packages. For streaming prediction, extract `20runs_Experiment_Codes.zip` and open the directory containing `paper_run_atari.py`. With a 210,000-observation trajectory from the [Atari Prediction Benchmark](https://github.com/kjaved0/atari-prediction-benchmark), an example run is

```bash
python paper_run_atari.py --dataset Pong.npz --game Pong --seed 202700 --init-std 0.01 --output-dir runs/Pong/seed_202700
```

For single-transition and minibatch replay, extract `ICLR_Main_Experiments_Minibatch_Uni_Sampling.zip`. See `Uniform_sampling.md` and `Minibatch_sampling_100K.md` in the respective folders for instructions. Both include saved results.

Atari trajectories and ROMs are external. The Slurm launchers also require a local `config.env` and `paper_game_order.txt`.
