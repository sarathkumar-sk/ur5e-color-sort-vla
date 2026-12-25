# UR5e colour sorting: RL teacher to VLA student

A simulated robot arm that follows a sentence such as "put the blue cube in the blue bin", using only camera images and its own joint readings.

![The final model sorting a cube](docs/media/vla3_success.gif)

**Read the full story, including every failure: [docs/ARTICLE.md](docs/ARTICLE.md)**

## Results

All results are in simulation, on scenarios never used in training.

| Policy | What it sees | Solved |
|---|---|---|
| Fixed controller | Exact positions | 200 of 200 |
| RL teacher (SAC) | Exact positions | 198 of 200 |
| VLA 1, 300 demos | Images and a sentence | 0 of 5 |
| VLA 2, 900 demos | Images and a sentence | 6 of 20 |
| **VLA 3, 3,900 demos** | Images and a sentence | **18 of 20** (95% interval: 70% to 97%) |

VLA 3 looks again every 3 moves. With the 10 moves used by the earlier versions, it solved 11 of 20. A final test on 100 new scenarios is still to come.

![Success of each VLA version](docs/media/chart_vla_success.png)

## How it works

```
MuJoCo scene ──> fixed controller ──> RL teacher ──> demonstrations ──> VLA
(robot, camera,   (proves the task     (learns with    (images, text,     (sees images and
 cubes, bins)      can be done)         exact positions) actions)          a sentence only)
```

- **Robot:** UR5e, Robotiq 2F-85 gripper, wrist-mounted RealSense D435i, plus a fixed overhead camera
- **Teacher:** SAC from Stable-Baselines3, trained on a 4-core PC in about 36 minutes
- **Student:** SmolVLA (450M parameters), fine-tuned with LeRobot on free Colab and Kaggle GPUs

## Quick start (Windows, PowerShell)

Needs [uv](https://docs.astral.sh/uv/).

```powershell
. .\env.ps1
uv venv --python 3.12 .venv
uv sync --extra dev --extra vla
python -m pytest -q
python -m colorsort.evaluate scripted -n 20 --videos 1 --out scripted
```

Every step, from training the teacher to running the VLA live, is in the [setup guide](docs/SETUP_GUIDE.md). The [project notes](docs/PROJECT_NOTES.md) explain the control, the reward and the design choices.

## Folders

| Folder | Contents |
|---|---|
| `src/colorsort` | Scene, control, RL training, recording, VLA and tests of each policy |
| `notebooks` | VLA training and testing on Colab and Kaggle |
| `docs` | Article, notes, setup guide, and videos in `docs/media/videos` |
| `tests` | Automated checks |
| `assets/menagerie` | Robot models |

The 3,900 recorded demos are on Hugging Face: [sarathkumar-sk/ur5e-color-sort](https://huggingface.co/datasets/sarathkumar-sk/ur5e-color-sort). The trained models are too large for this repository.

## Credits

Robot models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie); each keeps its own licence in `assets/menagerie`. The VLA is fine-tuned from [SmolVLA](https://huggingface.co/lerobot/smolvla_base) with [LeRobot](https://github.com/huggingface/lerobot).
