# Quadruped PointNav

Point-goal navigation for the Unitree Go1 quadruped in MuJoCo, trained with PPO
(Stable-Baselines3). Training happens in two stages:

1. **Walking**: learn a robust flat-ground locomotion policy that tracks velocity commands.
2. **Navigation**: warm-start from the walking policy and fine-tune a goal-conditioned
   policy that walks to a target (x, y) point.

## Demo

![Go1 walking to the goal in MuJoCo](assets/demo.gif)

[Watch the full demo video](demo.mp4) (Go1 navigating to a goal in MuJoCo).

| Start | Walking to the goal | Reached the goal |
|:---:|:---:|:---:|
| ![start](assets/s3.png) | ![mid](assets/s17.png) | ![goal](assets/s39.png) |

## How it is trained

![Full training pipeline: walking stage, checkpoint, then navigation stage](assets/training_pipeline.png)

The diagram is editable: open [`assets/training_pipeline.excalidraw`](assets/training_pipeline.excalidraw) at [excalidraw.com](https://excalidraw.com).

## Project layout

```
configs/       Default config and go1_flat.yaml override
controllers/   PD controller and actuator (torque-limit) model
env/           Locomotion and navigation Gymnasium envs, rewards, gait, curriculum,
               arena, goal sampling, domain randomization, terminations
robots/        go1.xml and mesh assets (from MuJoCo Menagerie)
utils/         Math helpers, robot wrapper, state, callbacks, training helpers
demo.mp4       Demo recording
Results/       Pretrained walking checkpoints (4M-30M steps)
train.py       Train the walking policy
train_nav.py   Train the navigation policy
evaluate.py    Roll out / record a walking policy
navigate.py    Run, tour or benchmark a navigation policy
view.py        Interactive standing-pose tuner
```

## Installation

Python 3.10-3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Train walking

```bash
python train.py --timesteps 30000000 --num-envs 16
python train.py --resume path/to/checkpoint.zip     # resume
```

Or skip this and use a checkpoint from `Results/`, e.g. `Results/go1_30000000_steps.zip`.

### 2. Train navigation

```bash
python train_nav.py --walking-model Results/go1_30000000_steps.zip --timesteps 8000000 --num-envs 32
```

Useful flags: `--max-distance`, `--arena X Y`, `--grid N`, `--no-walls`,
`--command-mode {tracking,zero}`, `--single-goal`.

### 3. Evaluate / run

```bash
# Walking policy (viewer, or --headless --record rollout.mp4)
python evaluate.py --model Results/go1_30000000_steps.zip --vx 0.4

# Navigation policy
python navigate.py --model path/to/nav_model.zip --goal 3 2
python navigate.py --model path/to/nav_model.zip --benchmark 50 --headless
python navigate.py --model path/to/nav_model.zip --tour
```

Training curves: `tensorboard --logdir logs`.

## Credits

- Robot model and meshes: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  Unitree Go1 (BSD-3-Clause, see `robots/assets/LICENSE_menagerie_go1`).
- Physics: [MuJoCo](https://mujoco.org). RL: [Stable-Baselines3](https://stable-baselines3.readthedocs.io).

## License

MIT for the code in this repo (see `LICENSE`). The Go1 assets keep their original BSD-3-Clause license.
