# See, Read, Act: Teaching a Robot Arm to Sort Coloured Cubes with Imitation Learning

**How reinforcement learning, a vision-language-action model and three rounds of training took a simulated UR5e from 0 of 5 to 87 of 100 unseen scenarios**

![The final model sorting a cube in a scenario it had never seen](media/vla3_success.gif)

*Left: the simulated robot. Right: what its wrist camera sees. The coloured boxes are drawn for viewers only. The model gets plain images.*

I wanted to build a complete "physical AI" project: a robot arm that looks through a camera, reads a sentence such as "put the blue cube in the blue bin", and does it.

The first model that used the cameras solved **0 of 5** scenarios. The third solved **87 of 100** scenarios it had never seen. This article covers everything in between, including what went wrong.

Everything here runs in simulation. No real robot was used.

## The task

- **Robot:** a UR5e arm with a Robotiq 2F-85 gripper and an Intel RealSense D435i camera on the wrist, simulated in MuJoCo.
- **Table:** a red, a green and a blue cube, plus three matching bins. The cubes move and the bins swap places every time. Each new arrangement is one **scenario**.
- **Instruction:** one sentence naming one cube.
- **Success:** the right cube is in the matching bin, released and at rest, within 20 simulated seconds. A cube in the wrong bin counts as a colour error.

The final model is a **VLA**, a vision-language-action model. It takes images and text and outputs robot movements. It gets two camera images, seven readings from the arm and the sentence. Nobody tells it where the cubes are.

## The plan: a teacher, then a student

Training a VLA by trial and error needs far more computing power than my PC has: 4 processor cores and no NVIDIA graphics card. So I split the problem in two.

1. **A teacher** learns to move, using reinforcement learning (RL). It is told the exact position of everything, so it doesn't need cameras.
2. **A student**, the VLA, watches recordings of the teacher and learns to do the same from images and a sentence.

The teacher learns *how to move*. The student learns *how to see and understand*.

## Step 1: prove the task is possible

Before any learning, I used a fixed controller with exact positions: hover, go down, close, lift, carry, release. It solved **200 of 200** scenarios.

![The fixed controller placing a cube](media/scripted.gif)

This matters more than it sounds. If training fails later, I know the scene isn't the reason.

All the controllers and models share the same five outputs, ten times per second: move in x, y and z, rotate, and open or close the gripper. Inverse kinematics turns those into six joint angles.

## Step 2: train the RL teacher

I used SAC (Soft Actor-Critic) from Stable-Baselines3. It stores past experience and learns from it many times, which suits a slow computer.

- **Input:** 26 numbers, such as where the cube is relative to the gripper.
- **Reward:** progress. Getting closer, gripping, lifting and moving towards the bin all raise a score, and the robot earns the *change* in that score. This stops it from collecting points by hovering in a good spot. Success adds a bonus, and colour errors cost points.
- **Head start:** every training batch was half recorded examples from the fixed controller and half the robot's own practice.
- **Growing difficulty:** one cube for the first 50,000 steps, then three.

### The scary part: 0% for 40,000 steps

![RL success during training](media/chart_rl_success.png)

For the first four checks the success rate was exactly zero. It is tempting to change everything at this point. But success only counts when gripping, carrying and releasing all work in one attempt, so a robot can improve a lot and still score 0%. I added a second number, how often it grips the cube, and let it run.

It then went from 12% at 60,000 steps to 88% at 80,000, and reached 50 of 50 at 140,000 steps, after about 36 minutes.

![The same scenario after 0, 60,000 and 140,000 training steps](media/rl_learning.gif)

*The same scenario after 0, 60,000 and 140,000 steps.*

I stopped there, froze that version and tested it on 200 new scenarios: **198 of 200 (99%)**. A typical attempt took 2.2 simulated seconds, faster than the 3.1 seconds of the fixed controller that gave it its examples.

One of the two failures:

![One of the teacher's two failures](media/rl_failure.gif)

## Step 3: record the teacher

The teacher then performed the task while both cameras recorded. Each recording stores the images, the arm's readings, the movements and a sentence. I used 8 different wordings and changed the lighting and shades slightly each time. An automatic test checks that no cube positions leak into the data, because that would be cheating.

![The teacher at work, with the wrist camera view](media/realsense_view.gif)

## Step 4: the first VLA. 0 out of 5

I fine-tuned **SmolVLA**, an open model with about 450 million parameters, on 300 recordings using a free Google Colab GPU.

Just getting it to run took several fixes:

| Problem | Fix |
|---|---|
| The planned training would have taken about 48 hours | The free T4 GPU doesn't natively support the number format SmolVLA loads in. I kept the model in 32-bit and used 16-bit only for the calculations: about 4.5 times faster |
| Checkpoints saved straight to Google Drive could have crashed the training | Saved on Colab's own disk and copied finished checkpoints across |
| Colab restarted and "lost" the code | One cell that rebuilds everything and finds the newest checkpoint |

The training ran without errors and the loss fell nicely. Then I tested it: **0 of 5, without gripping a single cube**.

![The first VLA reaching, missing and carrying nothing to the bins](media/vla1_fail.gif)

It had learned the *routine*: reach down, close, move to the bins. It just did that in the wrong place, and carried nothing.

To understand why, I measured its **aim**: from its first look at a new scenario, how far from the cube would it close the gripper? The teacher is off by about 1 cm. This model was off by **11.2 cm**, and it aimed at the right colour about as often as guessing. It was hardly using its eyes.

**Lesson 1: a falling loss doesn't mean the robot works.** It only means the model copies the recordings better.

## Step 5: the second VLA. 6 out of 20

I changed three things:

- **Unfroze the vision part.** In the first training it was locked, so it couldn't adapt to my scene.
- **Recorded 600 more demos, 900 in total.**
- **Added recoveries.** In about 400 demos the arm first drifts off course or grabs at nothing, and then the teacher shows how to recover. Before this, the model had only seen perfect runs, so it had no idea what to do after a mistake.

Colab's free GPU time ran out, so I moved to Kaggle's free T4. Seven and a half hours later it scored **6 of 20**.

![The second VLA failing in a new scenario](media/vla2_fail.gif)

Better, but still poor. The aim test explained it again:

| | New scenarios | Scenarios from its training |
|---|---|---|
| Typical aim miss | 8.6 cm | **1.7 cm** |
| Aims at the right colour | 15 of 30 | **12 of 12** |

It was excellent on scenarios it had seen and poor on new ones. **It had memorised its 900 demos instead of learning to look.**

**Lesson 2: test on training data as well as new data.** The gap between the two tells you what to fix. A model that is bad at both needs better training. A model that is only bad on new data needs more variety.

## Step 6: the third VLA. 18 out of 20

The answer was more scenarios. I recorded 3,000 more demos on my PC, which made **3,900 demos and 86,492 recorded moments**. The full dataset is [public on Hugging Face](https://huggingface.co/datasets/sarathkumar-sk/ur5e-color-sort).

That had its own problems:

- **A one-frame demo crashed the recorder.** In one recovery demo, the cube was already in the bin when recording started. The recorder now skips demos that short.
- **Joining the videos failed**, so the final dataset keeps one video file per part.
- **The recording was slow at first**, because each of the three recorders was trying to use every processor core.

The training took about nine and a half hours. This time I also changed **how often the robot looks**. The model plans 50 moves at a time. Until now the robot made 10 of them before looking again, but it closes the gripper at move 7 or 8. So it was grabbing based on its first glance. I let it look again every 3 moves.

![Success of each version](media/chart_vla_success.png)

| Version | Demos | Looks every | Solved |
|---|---|---|---|
| VLA 1 | 300 | 10 moves | 0 of 5 |
| VLA 2 | 900 | 10 moves | 6 of 20 |
| VLA 3 | 3,900 | 10 moves | 11 of 20 |
| **VLA 3** | **3,900** | **3 moves** | **18 of 20 (90%)** |

Both changes helped. More demos took it from 6 to 11, and looking more often took it from 11 to 18.

![The same scenario with all three versions](media/three_vlas.gif)

*The same scenario with all three versions. The third looks every 3 moves, the others every 10.*

![The third VLA improving during its training](media/vla3_progress.gif)

*One scenario after 0, 5,900, 11,800, 17,700 and 23,600 training steps.*

**Lesson 3: let the robot look again.** The model's first aim on a new scenario is still 3.9 cm off, more than the cube's own radius. It succeeds because it corrects itself on the way. No retraining was needed for that, only one setting.

## The final test: 87 out of 100

Twenty scenarios is a small test, and I had picked "every 3 moves" using those same 20. So I ran a final test on 100 scenarios that no earlier test had used, in several ways:

![Final test results](media/chart_final_test.png)

| Test | Solved | 95% interval | Colour errors |
|---|---|---|---|
| **Familiar sentences** | **87 of 100** | 79% to 92% | 4 |
| **Changed lighting, shades and camera position** | **85 of 100** | 77% to 91% | 6 |
| **Sentences it had never seen** | **76 of 100** | 67% to 83% | 15 |
| **All three cubes in a row, first try** | **4 of 100** | 2% to 10% | 17 |
| **All three cubes in a row, after the fix below** | **76 of 100** | 67% to 83% | 10 |

My goal was 70% for a single cube, and all three single-cube tests passed it. Changed lighting made little difference.

New sentences, such as "could you put away the red cube", were harder. The scenarios were the same, but colour errors rose from 4 to 15. So a new sentence sometimes makes it pick the wrong cube. More varied sentences in the demos should help.

### Why three cubes in a row failed

![The arm sorting the first cube, then getting lost above the bins](media/sort_fail.gif)

The first cube went into its bin in 86 of 100 scenarios, about as often as in the single-cube test. Then the arm got lost. It starts the second job right above a bin, where its wrist camera can't see the next cube. I checked its training data: only 14 of the 3,900 demos start above a bin, so it had hardly ever practised this.

### The fix: from 4 to 76

The fix needs no training: **after each cube, the arm returns to its starting position.** After it helped in 5 of 6 trial scenarios on my PC, I repeated the full test on the same 100 scenarios:

| Between cubes | All three sorted |
|---|---|
| Goes straight to the next cube | 4 of 100 |
| **Returns to the start first** | **76 of 100** |

![The same scenario with the return to the start: all three cubes sorted](media/sort_success.gif)

*The same scenario as above, now with the return to the start.*

In the 24 failures, the first cube was usually the problem: 17 of them stopped there. Once the first cube was in its bin, the arm finished the whole job in 76 of 83 scenarios.

**Lesson 4: a skill that works once may not work twice in a row.** Test the whole job, not only its parts.

## How it knows which cube is red

There is no separate colour detector in this project: no YOLO and no OpenCV colour filter. **The trained VLA (SmolVLA) learned to tell the colours apart by itself**, from the demonstrations.

It starts from a model that was already trained on general images and text. Its vision part, SigLIP, looks at the two camera images, and its language part reads the sentence. During training it saw 1,300 demos for each colour, and learned to connect the word "red" with the red cube and the red bin. Nobody gave it colour labels, boxes or cube positions.

I could watch this skill appear by counting how often its first aim on a new scenario was closest to the right cube. Guessing would give about 10 of 30:

| Version | Demos | Aims at the right colour |
|---|---|---|
| VLA 1 | 300 | 11 of 30 |
| VLA 2 | 900 | 15 of 30 |
| **VLA 3** | **3,900** | **28 of 30** |

The coloured boxes in my videos are not the model's detections. The simulator knows which pixels belong to each cube, and I used that to draw the boxes for viewers. The model never sees them.

## What still goes wrong

![A scenario the third VLA still fails](media/vla3_fail.gif)

Its usual mistakes are missing the cube, or picking the wrong colour. The limits, plainly:

- **The return to the start is a fixed movement I programmed.** The VLA didn't learn it. With more demos that start above the bins, it might not need it.
- **New sentences are harder** than the ones it was trained on.
- **It is only a simulation**, with three colours and one shape.

## How to improve it

**My own idea: put the camera on its own arm.** Today the RealSense sits on the gripper, so it moves whenever the gripper moves. Close to the cube, it loses sight of the bins, and the fingers can block part of the view. I would mount it on a separate, arm-like structure beside the robot. It could then keep the cube, the gripper and the bin in view at the same time, and move to a better angle when something is in the way.

I haven't tested this yet, so it is a hypothesis. The costs are extra hardware, a more careful calibration between camera and robot, and new demos for the new viewpoint. The setup already has a fixed camera above the table, so the fair experiment compares three versions on the same scenarios: wrist camera, separate camera arm, and both.

Other steps I would try:

- **More variety:** more scenarios, more shapes, and distracting objects.
- **Learn from its own mistakes:** let the VLA drive, and record the teacher's corrections where it goes wrong.
- **Use depth:** the RealSense measures distance, but SmolVLA only takes colour images.
- **Reinforcement learning on the VLA itself**, starting from this model.
- **A real robot:** with calibration, safety limits and some real demonstrations.

## What I would tell myself at the start

1. **Prove the task is solvable** before you train anything.
2. **Measure one simple thing**, like aim in centimetres. It explained every failure that the success rate couldn't.
3. **Don't trust the loss.** Watch the robot.
4. **Compare training scenarios with new scenarios** to tell memorising from learning.
5. **Try cheap changes first.** Looking more often cost nothing and took it from 11 to 18.
6. **Test the whole job.** One cube worked 87% of the time, but three in a row only 4%, until one small change made it 76%.
7. **You can do this for free.** A normal PC, plus the free GPUs on Colab and Kaggle, was enough.

The trained model is public as well, so you can run it yourself: [sarathkumar-sk/smolvla-ur5e-color-sort](https://huggingface.co/sarathkumar-sk/smolvla-ur5e-color-sort).

## All the videos

Successes and failures from every stage are in [`docs/media/videos`](media/videos).

| Videos | Stage |
|---|---|
| `01` | Fixed controller |
| `02` to `04` | RL teacher: learning, a success, a failure, and the camera view |
| `05` | First VLA, 5 failures |
| `06`, `07` | Second VLA: six test scenarios and one live failure |
| `09` | Third VLA improving during training |
| `10` | Third VLA on six test scenarios |
| `11` | Third VLA live on four more new scenarios, all four solved |
| `12` | The same scenario with all three versions |
| `13` | Final test: two failed three-cube sorts |
| `14` | Final test: new sentences, a success and a wrong colour |
| `15`, `16` | Final test: a familiar-sentence failure and a changed-lighting success |
| `17` | Final test: three cubes in a row after the fix, all sorted |

**Tools:** MuJoCo, MuJoCo Menagerie, Gymnasium, Stable-Baselines3, PyTorch, LeRobot, SmolVLA, Google Colab and Kaggle.
