

# nuPlan on Linux (Hybrid Imitation + RL Planner)

This repository documents the **Linux-based adaptation of nuPlan** focused on training a **hybrid planner** that combines **imitation learning (supervised warm-up)** and **reinforcement learning (DDPG fine-tuning)**.  
It builds on the official nuPlan devkit but extends it with reinforcement learning components for improved policy learning.



## Features
- Full **nuPlan devkit** setup for **Linux (Ubuntu 20.04/22.04)**.
- Supports **GPU acceleration** (CUDA + PyTorch Lightning).
- Implements a **hybrid imitation + RL training pipeline**:
  - Phase 1: Supervised imitation learning using expert trajectories.
  - Phase 2: Reinforcement learning (DDPG-based) with environment-driven rewards.
- Integrated with **nuBoard** for metrics, visualization, and trajectory analysis.
- Compatible with **closed-loop simulation** using the nuPlan framework.



## Installation

### 1. Clone repository
```bash
git clone https://github.com/wisamshaheen1/nuplan-linux-hybrid-planner.git
cd nuplan-linux-hybrid-planner
````

### 2. Create conda environment

```bash
conda create env -f nuplan.yaml
conda activate nuplan
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Make sure you have installed:

* **CUDA Toolkit** (11.8 or compatible with your GPU)
* **NVIDIA drivers** (latest version)
* **PyTorch GPU build**:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Running Training

### Train Hybrid Planner (IL + RL)

```bash
python training_scripts/hybrid_ddpg_planner_train.py
```

* Starts with **imitation learning warm-up** for stability.
* Continues with **reinforcement learning fine-tuning**.

### Run Simulation

```bash
python simulation/run_simulation.py \
    --config-path config \
    --config-name simulation \
    planner=hybrid_ddpg_planner \
    experiment_name=linux_hybrid_run
```

### Visualize Results in nuBoard

```bash
nuBoard --db simulation_output/*.db
```

---

## Repository Structure

```
newLinuxNuplan/
│── training_scripts/        # Training entry points (hybrid planner)
│── simulation/              # Closed-loop simulation scripts
│── configs/                 # Hydra/YAML configs
│── planners/                # Hybrid IL + RL planners
│── models/                  # Actor-Critic + CNN encoder architectures
│── requirements.txt         # Python dependencies
│── README.md                # This file
```

---

## Known Issues

* Requires significant GPU memory during RL training (recommend ≥16GB VRAM).
* Training is slow in reinforcement learning phase (\~5 days for 20 epochs).
* Hybrid planner needs careful tuning of warm-up length and reward weights.

---

## Citation

If you use this repo, please cite it as:

```
@misc{nuplanLinuxHybrid2025,
  author = {Shaheen, Wisam},
  title = {nuPlan on Linux with Hybrid Imitation + Reinforcement Learning Planner},
  year = {2025},
  url = {https://github.com/wisamshaheen1/newLinuxNuplan}
}
```
---

## Acknowledgements


* Original [nuPlan devkit](https://github.com/motional/nuplan-devkit)
* University of Limerick (MEng Edge Computing)
