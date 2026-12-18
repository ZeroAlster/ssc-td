<h1 align="center">Successor-Error Amplification<br>in Temporal-Difference Learning</h1>

<p align="center">
  <strong>Shayan Karimi</strong> · <strong>Richard S. Sutton</strong> · <strong>Arsalan Sharifnassab</strong><br>
  <em>International Conference on Learning Representations (ICLR 2027)</em>
</p>

With function approximation, a temporal-difference update at one state can change the prediction at its successor. We call this **successor shift**. Because the successor’s prediction also appears in the bootstrap target, its value error can amplify itself through the update. We call this **successor-error amplification**.

```mermaid
flowchart TB
    accTitle: Successor-Shift-Controlled Temporal-Difference Learning and Adaptive Successor-Shift-Controlled Temporal-Difference Learning
    accDescr: The fixed method uses a constant suppression strength. The adaptive method activates suppression when its online estimate indicates harm.
    F["<b>Successor-Shift-Controlled</b><br/><b>Temporal-Difference Learning</b>"]
    A["<b>Adaptive Successor-Shift-Controlled</b><br/><b>Temporal-Difference Learning</b>"]
    F --> C["Use a fixed suppression strength"]
    A --> D["Activate suppression when the<br/>online estimate indicates harm"]
    classDef fixed fill:#224CB0,stroke:#224CB0,color:#FFFFFF
    classDef adaptive fill:#076B63,stroke:#076B63,color:#FFFFFF
    classDef fixedRule fill:#EAF0FF,stroke:#7998E4,color:#173779
    classDef adaptiveRule fill:#DFF7F0,stroke:#54B3A3,color:#074C46
    class F fixed
    class A adaptive
    class C fixedRule
    class D adaptiveRule
```

The adaptive method estimates the average effect of successor shift on the successor’s squared value error. On the Atari Prediction Benchmark, it reduced lifetime mean squared error relative to standard temporal-difference learning on a majority of games.

## Experiments

Each folder contains the experimental materials for the corresponding section of the paper.

| Section | Experiment | Files |
| --- | --- | --- |
| 6.1 | Successor-error amplification in Mountain Car and CartPole | [Classic control](./6.1-classic-control/6.1-classic-control/) |
| 6.2 | Aligned, alternating, and mixed initial errors on a 20-state cycle | [Circular MDP](./6.2-circular-mdp/6.2-circular-mdp/) |
| 6.3 | Streaming prediction and uniform replay on 56 Atari games | [Atari prediction](./6.3-atari-prediction/6.3-atari-prediction/) |

## Quick start

From the repository root, run the following commands with Python 3.11.

```bash
python -m pip install numpy matplotlib gymnasium scipy Pillow

# Section 6.1
python 6.1-classic-control/6.1-classic-control/mountaincar_section_6_1_final_axis10_final.py
python 6.1-classic-control/6.1-classic-control/cartpole_section_6_1_final_axis10_final.py

# Section 6.2
python 6.2-circular-mdp/6.2-circular-mdp/circular_experiment_section6_2_updated.py
```

Section 6.1 includes the main plots and training histories. To unpack the [additional figures](./6.1-classic-control/6.1-classic-control/supplementary-figures.tar.xz), run `tar -xf supplementary-figures.tar.xz` from the directory containing the archive.

## Atari prediction

For **streaming prediction**, extract the [20-run experiment package](./6.3-atari-prediction/6.3-atari-prediction/20runs_Experiment_Codes.zip) and open the directory containing `paper_run_atari.py`. The experiments use trajectories from the [Atari Prediction Benchmark](https://github.com/kjaved0/atari-prediction-benchmark). To see the available options, run

```bash
python paper_run_atari.py --help
```

For **single-transition and minibatch replay**, extract the [replay experiment package](./6.3-atari-prediction/6.3-atari-prediction/ICLR_Main_Experiments_Minibatch_Uni_Sampling.zip). The package includes saved results and instructions in `Uniform_sampling.md` and `Minibatch_sampling_100K.md`.

Atari trajectories and ROMs are external. The Slurm launchers also require a local `config.env` and `paper_game_order.txt`.
