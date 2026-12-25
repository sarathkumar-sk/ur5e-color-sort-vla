# Project notes: UR5e colour sorting with RL and a VLA

Last updated: 25 December 2026, after the third VLA training.

This note explains how the project works and why it was built this way. For the commands to run it, see [SETUP_GUIDE.md](SETUP_GUIDE.md).

**Contents**

1. [Overview](#1-overview)
2. [Software](#2-software)
3. [The simulated environment](#3-the-simulated-environment)
4. [How the arm is controlled](#4-how-the-arm-is-controlled)
5. [The task and its rules](#5-the-task-and-its-rules)
6. [The hand-written controller](#6-the-hand-written-controller)
7. [The RL policy](#7-the-rl-policy)
8. [RL results so far](#8-rl-results-so-far)
9. [Watching and recording](#9-watching-and-recording)
10. [Demonstrations for the VLA](#10-demonstrations-for-the-vla)
11. [The VLA](#11-the-vla)
12. [How results are measured](#12-how-results-are-measured)
13. [Limitations](#13-limitations)
14. [Status](#14-status)
15. [Glossary](#15-glossary)

---

## 1. Overview

**Goal:** a robot arm that follows a sentence such as "put the red cube in the red bin", using only its cameras and its own joint readings.

```
MuJoCo environment
      ↓
Hand-written controller    proves the task can be done, gives RL some examples
      ↓
RL teacher                 learns the physical skill, told the exact positions
      ↓
Demonstrations             teacher's runs saved as images + sentence + actions
      ↓
VLA student                learns to do the task from images and a sentence
```

**Why two learning stages?** Training a VLA directly with RL needs far more computing power than this PC has. RL is much cheaper when the policy reads exact positions instead of images. So RL learns *how to move*, and the VLA learns *how to see and understand*.

## 2. Software

| Program | Version | Job |
|---|---|---|
| Python | 3.12 | Runs everything |
| MuJoCo | 4.2.0 | Physics and camera images |
| Gymnasium | 1.4.0 | Standard interface between simulator and RL |
| Stable-Baselines3 | 2.9.2 | The SAC algorithm |
| PyTorch | 2.15.0 (CPU) | Neural networks |
| LeRobot | 0.7.1 | Dataset format and SmolVLA |

The robot models come from **MuJoCo Menagerie**, Google DeepMind's model library. The exact version is recorded in `assets/menagerie/COMMIT`.

The PC has 4 processor cores, 16 GB of memory and no NVIDIA GPU. RL runs on the processor. VLA training needs a cloud GPU.

## 3. The simulated environment

Code: `scene.py`, with all sizes in `config.py`.

**Robot**

- **Arm:** Universal Robots UR5e, 6 joints.
- **Gripper:** Robotiq 2F-85, two fingers, opens to about 85 mm.
- **Camera:** Intel RealSense D435i, mounted beside the gripper.

**Objects**

| Object | Details |
|---|---|
| Table | 1.1 x 1.2 m; its surface is height zero |
| Cubes | Red, green, blue; 4 cm wide; 50 g |
| Bins | Red, green, blue; 10 cm wide inside, 4 cm high |

**What changes every episode**

- Cube positions inside a 20 x 30 cm area, at least 10 cm apart so the fingers fit between them.
- Cube rotation, up to 45° either way.
- Which bin is in which of the three slots.
- Which cube is named in the instruction.
- In 40% of episodes, one or two of the other cubes start in their bins. This prepares the policy for the later steps of a full sort.

**Cameras**

| Camera | View | Why |
|---|---|---|
| `wrist` | Moves with the gripper; 42° view, matching the D435i colour camera | Close view for grasping |
| `overhead` | Fixed, sees all cubes and bins | The wrist camera loses the bins during a grasp |

Both give 256 x 256 colour images for the VLA. A third camera, `demo`, is only for videos.

**Physics:** steps of 2 milliseconds, 500 per simulated second.

## 4. How the arm is controlled

Code: `control.py`. The hand-written controller and RL policy use this system, and so does the VLA.

```
Policy output (5 numbers)
      ↓
New gripper target
      ↓
Safety limits
      ↓
Inverse kinematics  →  6 joint angles
      ↓
Joint position servos
      ↓
MuJoCo physics (50 steps of 2 ms), then repeat
```

This runs 10 times per simulated second.

### The five action numbers

Each is between -1 and 1.

| Number | Meaning | Largest change per action |
|---|---|---|
| 1, 2, 3 | Move in x, y, z | 3 cm per axis |
| 4 | Rotate about the vertical | 0.2 rad (about 11°) |
| 5 | Gripper | -1 = fully open, 1 = fully closed |

### Safety limits

The gripper centre must stay inside x 0.30 to 0.70 m, y -0.30 to 0.34 m and z 0.018 to 0.35 m. The lowest height keeps the fingertips off the table. Rotation is limited to 90° either way.

### Inverse kinematics (IK)

IK answers: "which joint angles put the gripper here?"

MuJoCo provides the arm's current pose and its **Jacobian**, which says how each joint moves the gripper. The solver itself was written for this project, using **damped least squares**:

1. Measure the gap between the current and wanted gripper pose.
2. Use the Jacobian to find a small joint change that shrinks the gap.
3. Repeat, up to 12 times.

- **Damping** keeps it stable near awkward arm poses.
- If it can't reach a good solution, the arm keeps its last joint target.
- The gripper is always held pointing straight down.
- It runs on a separate copy of the robot, so it never disturbs the simulation.

### Joint control

- **Position servos** from the UR5e model push each joint towards its angle: harder when further away, with damping to prevent overshoot.
- **Smooth targets:** the goal moves gradually across the 50 physics steps instead of jumping.
- **Gravity compensation:** gravity is cancelled for the arm and gripper, similar to what a real UR controller does.
- **Lag compensation:** the servos trailed about 0.2 seconds behind a moving goal, so they are told to aim that far ahead.

In a test with random movements, the typical position error was about 1.5 mm and the largest 4 mm.

## 5. The task and its rules

Code: `env.py`.

One episode is one instruction: move one named cube to its matching bin. The limit is 200 actions, or 20 simulated seconds.

| Outcome | Rule |
|---|---|
| **Success** | The named cube is in the matching bin, released and at rest |
| **Colour error** | The named cube is in a wrong bin, or a different cube was put in any bin |
| **Lost cube** | The named cube fell off the table |
| **Timeout** | 20 seconds passed |

A cube that started in its bin does not count as a success or an error.

## 6. The hand-written controller

Code: `scripted.py`. This has no learning. It reads exact positions and follows fixed steps:

hover → descend → close → lift → carry → lower → release

If it drops the cube, it starts again.

**Result:** 200 of 200 unseen layouts (95% interval: 98.1% to 100%), typically in 3.1 simulated seconds.

It has two jobs: proving the scene is solvable before any training, and giving RL some examples.

## 7. The RL policy

Code: `train_rl.py`.

### Algorithm: SAC (Soft Actor-Critic)

SAC trains two kinds of network:

- **Actor:** the policy. It chooses the action.
- **Critics:** two networks that estimate how much future reward an action will bring. The actor learns to choose what the critics rate highly.

"Soft" means it is also rewarded for keeping some randomness, so it keeps exploring.

**Why SAC and not PPO?** SAC stores past experience and learns from it many times. PPO throws experience away after each update, so it usually needs many more simulation steps. That matters on 4 processor cores.

### What the policy reads: 26 numbers

| Numbers | Content |
|---|---|
| 3 | Gripper position |
| 2 | Gripper rotation (sine and cosine) |
| 2 | Gripper opening, and the last gripper command |
| 1 | Whether the named cube is held (both fingers touching it) |
| 3 | Named cube's position, relative to the gripper |
| 2 | Cube's rotation relative to the gripper |
| 1 | Cube's height |
| 3 | Matching bin's position, relative to the gripper |
| 1 | Time used |
| 8 | The other two cubes: present or not, and position |

It gets no images and no text. "Named cube" and "matching bin" are worked out for it, so it never has to recognise colours. Learning that is the VLA's job.

### Reward

The main reward is **progress**. The state gets a score, and the policy earns twice the change in that score at each step.

| Part of the score | Value |
|---|---|
| Gripper near the cube | up to 1 |
| Gripper lined up with the cube's sides | up to 0.3 |
| Cube held | +1 |
| Cube lifted (full value at 7 cm) | up to 1 |
| Held cube near its bin | up to 2, mostly only when lifted |
| Cube in the matching bin | whole score becomes 7 |

Added on top:

| Event | Reward |
|---|---|
| Success | +10 |
| Colour error or lost cube | -3 |
| Every step (encourages speed) | -0.02 |
| Disturbing other cubes | -5 per metre moved, capped per step |
| Jerky motion | small penalty |

Rewarding the *change* in score stops the policy from collecting reward by hovering in a good position forever.

### Training steps

1. **Examples.** The hand-written controller runs 200 episodes with random errors added for variety. The successful ones gave 7,942 recorded steps.
2. **Practice.** Four simulated robots run at the same time.
3. **Mixed learning.** Every batch of 256 steps is half examples and half the policy's own experience.
4. **Growing difficulty.** One cube for the first 50,000 steps, then three.
5. **Checks.** Every 10,000 steps it is tested on 50 separate layouts with three cubes, no help and no added randomness. The best version is saved to `runs/teacher/best.zip`.

### Settings

| Setting | Value |
|---|---|
| Network | 2 hidden layers of 256 units |
| Learning rate | 0.0003 |
| Batch size | 256 |
| Discount (how much the future matters) | 0.97 |
| Learning updates | 2 for every 4 simulation steps |
| Experience memory | 400,000 steps |
| Layer normalisation | In the critics, to keep their estimates stable |

## 8. RL results

### Official test: passed

The 140,000-step version, on 200 layouts it had never seen:

| Measure | Result |
|---|---|
| **Success** | **198 of 200 (99%)**, 95% interval 96.4% to 99.7% |
| Red / green / blue | 56 of 56 / 70 of 71 / 72 of 73 |
| Colour errors | 1 |
| Cube grasped | 200 of 200 |
| Typical length | 2.2 simulated seconds (hand-written controller: 3.1) |

The version was chosen and frozen before the test. Its file is `runs/teacher/teacher_final.zip`.

### Progress checks during training

Each check uses the same 50 layouts.

| Steps | Training time | Success | Colour errors | Typical length |
|---|---|---|---|---|
| 10,000 | 3.3 min | 0% | 0 | timeout |
| 20,000 | 6.1 min | 0% | 0 | timeout |
| 30,000 | 8.1 min | 0% | 0 | timeout |
| 40,000 | 9.9 min | 0% | 2 | timeout |
| 50,000 | 11.7 min | 4% | 1 | timeout |
| 60,000 | 13.9 min | 12% | 0 | timeout |
| 70,000 | 17.0 min | 56% | 0 | 4.0 s |
| 80,000 | 20.1 min | 88% | 2 | 2.5 s |
| 90,000 | 22.8 min | 94% | 0 | 2.7 s |
| 100,000 | 25.3 min | 88% | 0 | 2.6 s |
| 110,000 | 28.4 min | 96% | 0 | 2.4 s |
| 120,000 | 31.7 min | 96% | 0 | 2.5 s |
| 130,000 | 34.0 min | 98% | 0 | 2.4 s |
| 140,000 | 36.4 min | **100%** | 0 | 2.3 s |

**Reading this table**

- Long periods at 0% are normal. Success counts only when grasping, carrying and releasing all work in one attempt.
- Moving between 88% and 94% may be just chance: it is a difference of 3 layouts out of 50.
- Training was planned for 400,000 steps but stopped shortly after 140,000. The progress check had reached 100%, so it could no longer show improvement, and the official test passed.

## 9. Watching and recording

| Tool | What it does | Where files go |
|---|---|---|
| `watch.py` | Opens MuJoCo's window, plays the newest policy, records every attempt | `runs/teacher/viewer` |
| `film.py` | Films each saved version on the same layout | `runs/teacher/live` |
| `live.html` | Progress page with the chart and clips | <http://localhost:8765> |

These are separate from training, which has no display and runs faster than real time.

## 10. Demonstrations for the VLA

Code: `record.py`, `language.py`. This table describes the first 300. Another 3,600 followed, more than a third of them with recoveries; see section 11.

| Measure | Result |
|---|---|
| Episodes | 300, all successful |
| Balance | 100 red, 100 green, 100 blue |
| Recorded steps | 6,898 |
| Episode length | 1.6 to 3.9 seconds, typically 2.3 |
| Different sentences | 24 (8 wordings x 3 colours) |
| Upload file | `runs/colorsort_cloud.zip`, 60 MB |

Each step stores:

- Wrist and overhead images
- 7 arm readings: 6 joint angles and the gripper opening
- The 5 action numbers
- The instruction

**Variety:** lighting, table shade, cube and bin shade and camera position change slightly between episodes, so the VLA doesn't depend on one exact look.

**Wordings:** 8 are used in training. 4 others are kept back to test whether the VLA understands the request or only memorised sentences.

**No cheating:** an automated test confirms the dataset has no cube or bin positions. The VLA must find them in the images.

## 11. The VLA

Code: `vla.py`, `train_vla.py`, `aim.py`, and the notebooks.

**Model:** SmolVLA from Hugging Face, about 450 million parameters. It is already pretrained on robot data, so we only fine-tune it.

| | RL teacher | VLA student |
|---|---|---|
| Sees | 26 exact numbers | 2 images, 7 arm readings, 1 sentence |
| Knows where the cube is | Told | Must find it |
| Understands language | No | Yes |
| Learns by | Trial and error, plus examples | Copying the teacher |
| Trained on | A 4-core PC | Cloud GPU |

**Action chunks:** SmolVLA predicts 50 actions at a time. It first made 10 of them before looking again. The gripper closes at move 7 or 8, so it acted on its first glance. Looking again every 3 moves lets it correct its aim.

### Three trainings

| | VLA 1 | VLA 2 | VLA 3 |
|---|---|---|---|
| Demonstrations | 300 | 900 | 3,900 |
| With recoveries | None | About 400 | Roughly 1,400 |
| Vision part | Frozen | Trained | Trained |
| Steps x batch | 10,000 x 16 | 20,400 x 8 | 23,600 x 8 |
| Aim miss on new tables | 11.2 cm | 8.4 cm | 3.9 cm |
| Aims at the right colour | 11 of 30 | 15 of 30 | 28 of 30 |
| Solved, looking every 10 moves | 0 of 5 | 6 of 20 | 11 of 20 |
| **Solved, looking every 3 moves** | not tested | not tested | **18 of 20** |
| **Final test, 100 new layouts** | not tested | not tested | **87 of 100** |

The aim numbers were measured on Kaggle with the same 30 tables. VLA 2 missed by only 1.7 cm on tables from its training, which showed it had memorised them.

The choice of 3 moves was made after seeing both settings on the same 20 tables. The final 100-layout test therefore uses tables that no earlier test has used.

### Final test of VLA 3

| Test | Solved | 95% interval | Colour errors |
|---|---|---|---|
| Familiar sentences | 87 of 100 | 79% to 92% | 4 |
| Changed lighting | 85 of 100 | 77% to 91% | 6 |
| New sentences | 76 of 100 | 67% to 83% | 15 |
| Three cubes in a row, no return to the start | 4 of 100 | 2% to 10% | 17 |
| Three cubes in a row, returning to the start | 76 of 100 | 67% to 83% | 10 |

In the first three-cube test, the first cube was placed 86 times. The arm then starts above a bin, where it can't see the next cube. `colorsort.vla --sort` now returns to the start after each cube. This is a fixed movement, not a learned one. It raised the score from 4 to 76 on the same 100 layouts.

## 12. How results are measured

- **Separate layouts** for training, progress checks and final tests, so a policy can't pass by memorising.
- **Trial counts and 95% intervals** are always reported. The interval shows how far the true rate could be from the measured one.
- The controller, teacher and VLA are all tested on layouts from the same fixed list.
- The VLA is also tested on unused wordings and changed lighting.
- A full three-cube sort is tested as three instructions in a row.

| Stage | Pass mark | Layouts |
|---|---|---|
| Hand-written controller | 95% | 200 |
| RL teacher | 90% | 200 |
| VLA | 70% (goal) | 100 |

## 13. Limitations

- **Simulation only.** A real arm would also need camera calibration, a robot driver, safety limits and probably real demonstrations.
- **The gripper only points down.** Fine for cubes on a table, but not for objects needing a tilted grasp.
- **Simple shapes and three colours.** Other objects would need new training.
- **Matching colours only.** "Put the red cube in the blue bin" is not part of the task.
- **The teacher can't see.** It needs exact positions, so it could not run on a real robot without a separate vision system.

## 14. Status

| Stage | Status |
|---|---|
| Environment and arm control | Done, tested |
| Hand-written controller | Done, 200 of 200 |
| RL teacher | Done, 198 of 200 |
| Demonstrations | Done, 3,900 episodes |
| VLA training | Done |
| Final 100-layout tests | Done, 87 of 100 for one cube |
| Three-cube sort with return to the start | Done, 76 of 100 |

## 15. Glossary

| Term | Meaning |
|---|---|
| **Policy** | The function that decides the next action |
| **Episode** | One attempt at the task |
| **Step** | One action, 0.1 simulated seconds |
| **Reward** | The score RL tries to increase |
| **Critic** | A network that predicts future reward |
| **IK** | Inverse kinematics: gripper position to joint angles |
| **Jacobian** | How much each joint moves the gripper |
| **Degree of freedom** | One independent way to move; the UR5e has six |
| **Teacher and student** | A model with extra information trains one without it |
| **VLA** | Vision-language-action model: images and text in, robot actions out |
| **Fine-tuning** | Further training of an already trained model on your own data |
| **Checkpoint** | A saved version of a model |
