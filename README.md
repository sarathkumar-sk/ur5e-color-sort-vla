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
| **VLA 3, 3,900 demos** | Images and a sentence | **87 of 100** (95% interval: 79% to 92%) |

VLA 3 looks again every 3 moves. In the final test it faced the same 100 new scenarios in several ways:

![Final test results](docs/media/chart_final_test.png)

Three cubes in a row first failed because the arm started its next job above a bin, where it can't see the next cube. Returning to the start after each cube took it from 4 to **76 of 100**, with no extra training.

![Sorting all three cubes](docs/media/sort_success.gif)

## How it works

```
MuJoCo scene ──> fixed controller ──> RL teacher ──> demonstrations ──> VLA
(robot, camera,   (proves the task     (learns with    (images, text,     (sees images and
 cubes, bins)      can be done)         exact positions) actions)          a sentence only)
```

- **Robot:** UR5e, Robotiq 2F-85 gripper, wrist-mounted RealSense D435i, plus a fixed overhead camera
- **Teacher:** SAC from Stable-Baselines3, trained on a 4-core PC in about 36 minutes
- **Student:** SmolVLA (450M parameters), fine-tuned with LeRobot on free Colab and Kaggle GPUs

## Run it yourself

Tested on Windows 11 with 16 GB of memory and no NVIDIA GPU. You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) and about 10 GB of free space.

### 1. Install

In PowerShell:

```powershell
git clone https://github.com/sarathkumar-sk/ur5e-color-sort-vla.git
cd ur5e-color-sort-vla
. .\env.ps1
uv venv --python 3.12 .venv
uv sync --extra dev --extra vla
```

Run `. .\env.ps1` again in every new PowerShell window. If Windows blocks it, first run `Set-ExecutionPolicy -Scope Process Bypass`.

### 2. Check that it works

```powershell
python -m colorsort.evaluate scripted -n 5 --videos 1 --out scripted
```

The fixed controller should solve 5 of 5. The video is saved in `runs/scripted`.

### 3. Watch the trained RL teacher live

The trained teacher is included, so this works straight away:

```powershell
python -m colorsort.watch --policy models/teacher.zip --episodes 5
```

A MuJoCo window opens. Drag to rotate, scroll to zoom, close it to stop. To measure its success rate:

```powershell
python -m colorsort.evaluate models/teacher.zip -n 200 --videos 3 --out teacher_test
```

### 4. Train your own RL teacher

```powershell
python -m colorsort.train_rl --steps 400000 --out teacher
```

It stayed at 0% until 40,000 steps in our run, then reached 100% of its 50 check scenarios after about 36 minutes. You can stop it with Ctrl+C once it stays above 95%. The best version is `runs/teacher/best.zip`.

### 5. Get the demonstrations

Download our 3,900 demos (586 MB):

```powershell
hf download sarathkumar-sk/ur5e-color-sort --repo-type dataset --local-dir runs/dataset_v3
```

Or record your own:

```powershell
python -m colorsort.record --teacher models/teacher.zip --episodes 300
```

### 6. Train the VLA

This needs an NVIDIA GPU. We used the free ones on Colab and Kaggle, with the notebooks in `notebooks`. Follow steps 7 and 8 of the [setup guide](docs/SETUP_GUIDE.md).

### 7. Run the VLA live

Download our [trained VLA](https://huggingface.co/sarathkumar-sk/smolvla-ur5e-color-sort) (about 900 MB), then watch it work:

```powershell
hf download sarathkumar-sk/smolvla-ur5e-color-sort --local-dir runs/vla
python -m colorsort.watch --vla runs/vla --every 3 --episodes 3
```

To run your own model, use its folder instead of `runs/vla`.

It works without a GPU, but needs about 4 GB of free memory and pauses for a few seconds each time it looks. The first run also downloads SmolVLA's base model (about 2 GB).

The [project notes](docs/PROJECT_NOTES.md) explain the control, the reward and the design choices.

## Folders

| Folder | Contents |
|---|---|
| `src/colorsort` | Scene, control, RL training, recording, VLA and tests of each policy |
| `notebooks` | VLA training and testing on Colab and Kaggle |
| `docs` | Article, notes, setup guide, and videos in `docs/media/videos` |
| `models` | The trained RL teacher |
| `tests` | Automated checks |
| `assets/menagerie` | Robot models |

The 3,900 recorded demos are on Hugging Face: [sarathkumar-sk/ur5e-color-sort](https://huggingface.co/datasets/sarathkumar-sk/ur5e-color-sort). The trained VLA is there too: [sarathkumar-sk/smolvla-ur5e-color-sort](https://huggingface.co/sarathkumar-sk/smolvla-ur5e-color-sort).

## Credits

Robot models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie); each keeps its own licence in `assets/menagerie`. The VLA is fine-tuned from [SmolVLA](https://huggingface.co/lerobot/smolvla_base) with [LeRobot](https://github.com/huggingface/lerobot).
