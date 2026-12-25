# Setup guide: from an empty PC to a robot that sorts cubes from a sentence

## How the project fits together

```
MuJoCo scene ──> scripted controller ──> RL teacher ──> demonstrations ──> VLA
(robot, camera,   (proves the task      (learns with    (images, text,     (sees images and
 cubes, bins)      can be done)          exact positions) actions)          a sentence only)
```

- **MuJoCo** simulates the physics: arm, gripper, cubes and bins.
- **RL teacher** learns by trial and error, helped by some scripted examples. It is told where things are.
- **VLA** (vision-language-action model) learns by watching the teacher. It must find the right colour itself.

## What you need

| Item | Why |
|---|---|
| Windows PC, 16 GB RAM, about 15 GB free on D: | Simulation and RL run on the processor |
| [uv](https://docs.astral.sh/uv/) | Installs Python 3.12 and all packages |
| [Git](https://git-scm.com/) | Downloads the robot models |
| Kaggle or Google Colab account, or another NVIDIA GPU | VLA training |

Close browsers and other heavy programs before training.

## Step 1. Install everything

Download the project, then stay in its folder:

```powershell
git clone https://github.com/sarathkumar-sk/ur5e-color-sort-vla.git
cd ur5e-color-sort-vla
```

Open PowerShell in the project folder. The first line keeps all downloads on D:. Run it in every new window.

```powershell
. .\env.ps1
```

```powershell
uv venv --python 3.12 .venv
```

```powershell
uv sync --extra dev --extra vla
```

## Step 2. Robot models

Already included in `assets/menagerie`: the UR5e arm, Robotiq 2F-85 gripper and RealSense D435i from MuJoCo Menagerie. `assets/menagerie/COMMIT` records the exact version.

## Step 3. Check that it works

```powershell
python -m pytest -q
```

Every test should pass.

## Step 4. Scripted controller

Runs 200 random layouts and saves a video in `runs/scripted`.

```powershell
python -m colorsort.evaluate scripted -n 200 --videos 1 --out scripted
```

## Step 5. Train the RL teacher

```powershell
python -m colorsort.train_rl --steps 400000 --out teacher
```

It prints the success rate regularly and keeps the best version in `runs/teacher/best.zip`. Early readings of 0% are normal: in our run it stayed at 0% until 40,000 steps, then reached 100% of 50 checks at 140,000 steps after about 36 minutes. You can stop it with Ctrl+C once it stays above 95%.

**Watch it in MuJoCo.** Opens MuJoCo's own window with the newest policy and saves every attempt to `runs/teacher/viewer`. Drag to rotate, scroll to zoom, close the window to stop. It slows training a little.

```powershell
python -m colorsort.watch
```

**Record progress.** Films each saved version and builds a progress page in `runs/teacher/live`:

```powershell
python -m colorsort.film
```

To see that page, run this and open <http://localhost:8765>:

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory runs/teacher/live
```

Test it on 200 layouts it has never seen:

```powershell
python -m colorsort.evaluate runs/teacher/best.zip -n 200 --videos 3 --out teacher_test
```

## Step 6. Record demonstrations

Safe to stop and restart: it continues from the last finished episode. `--recover` makes the arm drift or miss first, so the demos also show how to recover.

```powershell
python -m colorsort.record --teacher runs/teacher/best.zip --episodes 300 --out demos_a
```

```powershell
python -m colorsort.record --teacher runs/teacher/best.zip --episodes 600 --start 300 --recover --out demos_b
```

Give every part its own `--start`, so no table is repeated. Three recorders at once worked well on 4 cores after setting `$env:OMP_NUM_THREADS=1`. Then join the parts:

```powershell
python -m colorsort.join dataset_v3 demos_a demos_b
```

Our final model used 3,900 demos. With 900 it memorised its training tables.

## Step 7. Train the VLA in the cloud

`--model` is the model to continue from. Our three trainings continued from each other: 300, then 900, then 3,900 demos. The first one used `notebooks/train_smolvla.ipynb` on Colab.

```powershell
python -m colorsort.pack --dataset dataset_v3 --out colorsort_kaggle_v3.zip --model PATH_TO_PREVIOUS_MODEL
```

1. Upload the zip to Kaggle as a **private** dataset.
2. Import `notebooks/train_smolvla_kaggle.ipynb`, attach the dataset, choose **GPU T4 x2** and turn **Internet** on.
3. Run cells 1 to 3. They time the training and choose settings that fit the time limit.
4. Use **Save Version > Save & Run All**. Allow about 11 hours.
5. Download `results_v3.zip` from the Output tab.

## Step 8. Test the VLA

On Kaggle, `notebooks/final_test_kaggle.ipynb` runs four tests on 100 new layouts each: familiar wordings, new wordings, changed lighting and full three-cube sorting. Pack the model for it:

```powershell
python -m colorsort.pack --dataset none --out colorsort_final.zip --model PATH_TO_MODEL --model-name final_model
```

Or watch it live on your PC. It works without a GPU, but pauses for a few seconds each time it looks:

```powershell
python -m colorsort.watch --vla PATH_TO_MODEL --every 3 --episodes 4
```

## What each file does

| File in `src/colorsort` | Job |
|---|---|
| `config.py` | All sizes, limits and timings. Start here to change the task. |
| `scene.py` | Builds the robot, camera, table, cubes and bins |
| `control.py` | Turns "move left 3 cm" into joint angles |
| `env.py` | Episodes, reward, and the rules for success and colour errors |
| `scripted.py` | The hand-written controller |
| `train_rl.py` | RL training |
| `record.py`, `language.py` | Demonstrations and instruction wordings |
| `vla.py` | Runs and tests the trained VLA |
| `evaluate.py` | Success rates with confidence intervals, and videos |
| `watch.py`, `film.py`, `live.html` | Live MuJoCo window, training videos, progress page |
| `join.py`, `pack.py` | Join recorded parts; make the zip for the cloud |
| `aim.py` | How many centimetres the VLA would miss by |
| `train_vla.py`, `budget.py`, `progress.py` | VLA training on free GPUs, its time limit, and its charts and videos |

## If something goes wrong

| Problem | Fix |
|---|---|
| "No space left" while C: is full | You skipped `. .\env.ps1`, so downloads went to C: |
| Out of memory during RL | Close other programs, or add `--envs 2` |
| "CUDA out of memory" in Colab | Lower `BATCH` to 16, then 8 |
| The VLA grabs next to the cube | Use `--every 3`, so it looks more often |
| Colab disconnects | Rerun the first two code cells and the helper cell, then the resume cell |
