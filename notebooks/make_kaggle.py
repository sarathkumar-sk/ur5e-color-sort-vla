"""Writes train_smolvla_kaggle.ipynb: the third training, for Kaggle's free T4 GPU."""
import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = r'''import glob, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # the training uses one GPU
IN, WORK, OUT = Path('/kaggle/input'), Path('/tmp/colorsort'), Path('/kaggle/working')
find = lambda name: [Path(p) for p in glob.glob(f'{IN}/**/{name}', recursive=True)]
gpu = subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True, capture_output=True, text=True).stdout
print('GPU:', gpu.strip() or 'none')
if 'T4' not in gpu:
    raise SystemExit('Choose Settings > Accelerator > GPU T4 x2, then run this again.')
if not WORK.exists():
    code = [p.parents[3] for p in find('runs/dataset_v3/meta/info.json')]  # Kaggle unpacks an uploaded zip
    zips = find('colorsort_kaggle_v3*.zip')
    if code:
        shutil.copytree(code[0], WORK)
    elif zips:
        shutil.unpack_archive(zips[0], WORK)
    else:
        raise SystemExit('Attach the dataset with colorsort_kaggle_v3.zip (Add Input), then run this again.')
os.chdir(WORK)
!pip install -q "lerobot[dataset,smolvla]==0.7.1" "mujoco==4.2.0" "stable-baselines3==2.9.2" "imageio[ffmpeg]"
sys.path.insert(0, f'{WORK}/src')
os.environ['PYTHONPATH'] = f'{WORK}/src'
OLD = f'{WORK}/runs/old_model'  # the second trained model: this training continues from it

def draws(gl):
    """Can the simulator draw camera pictures with this method?"""
    test = "from colorsort.env import ColorSortEnv; from colorsort.view import two_views; e = ColorSortEnv(); e.reset(seed=1); two_views(e, 'x')"
    r = subprocess.run([sys.executable, '-c', test], env={**os.environ, 'MUJOCO_GL': gl}, capture_output=True, text=True)
    if r.returncode:
        print(gl, 'failed:', r.stderr[-600:])
    return r.returncode == 0

if draws('egl'):
    os.environ['MUJOCO_GL'] = 'egl'
else:
    !apt-get update -qq && apt-get install -y -qq libegl1 libgles2 libosmesa6 > /dev/null
    os.environ['MUJOCO_GL'] = next((g for g in ('egl', 'osmesa') if draws(g)), 'none')
if os.environ['MUJOCO_GL'] == 'none':
    raise SystemExit('The simulator cannot draw here. Read the output above for the reason.')
ok = subprocess.run([sys.executable, '-c', "import torch, colorsort.aim, colorsort.vla; assert torch.cuda.is_available(); print('colorsort ready, torch', torch.__version__)"])
if ok.returncode:
    raise SystemExit('Setup failed. Read the output above for the reason.')
print('drawing with', os.environ['MUJOCO_GL'])'''

SETTINGS = r'''from colorsort.budget import choose, seconds_per_step
from colorsort.progress import save_small
HOURS = 8  # training time; Kaggle stops a session at 12 hours, and the videos and tests need some too
SAVES = OUT / 'checkpoints_v3'
SAVES.mkdir(exist_ok=True)
for old in find('checkpoints_v3/*'):  # from an earlier run, if you attached its output
    dest = SAVES / old.name
    if old.is_dir() and old.name.isdigit() and not dest.exists():
        shutil.copytree(old, dest)
    elif old.is_file() and old.name.startswith('log_'):
        shutil.copy(old, dest)

def saved_steps():
    return sorted(int(c.name) for c in SAVES.iterdir() if c.name.isdigit())

OFFSET = max(saved_steps(), default=0)
START = str(SAVES / f'{OFFSET:06d}') if OFFSET else OLD
COMMON = ' '.join([
    'python -m colorsort.train_vla',
    f'--policy.path={START}',
    '--policy.push_to_hub=false',
    '--policy.device=cuda',
    '--policy.freeze_vision_encoder=false',
    '--policy.train_expert_only=false',
    '--policy.optimizer_lr=5e-5',
    '--dataset.repo_id=local/ur5e_color_sort',
    f'--dataset.root={WORK}/runs/dataset_v3',
    '--accelerator.mixed_precision=fp16',
    '--trackio.enable=false',
    '--env_eval_freq=0',
    '--num_workers=2',
    """--rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'""",
])
print('settings ready. Steps already done:', OFFSET)'''

SPEED = r'''print('AIM BEFORE THIS TRAINING')
!python -m colorsort.aim {START}
speeds = {}
for b in (8, 16):
    print('BATCH', b, flush=True)
    log = Path(f'/tmp/speed_{b}.txt')
    subprocess.run(f'rm -rf /tmp/speed; {COMMON} --output_dir=/tmp/speed --batch_size={b} --steps=30 --log_freq=10 --save_checkpoint=false > {log} 2>&1', shell=True)
    text = log.read_text(errors='ignore')
    speeds[b] = seconds_per_step(text)
    found = re.findall(r'step:\d.*', text)
    print('\n'.join(found) if speeds[b] else text[-2500:])
print('seconds per step:', speeds)
BATCH, STEPS, SAVE_EVERY = choose(speeds, HOURS)
print(f'CHOSEN: batch {BATCH}, {STEPS} steps, saving every {SAVE_EVERY}, about {STEPS * speeds[BATCH] / 3600:.1f} hours')'''

TRAIN = r'''TRAIN = Path('/tmp/train_v3')
LOG = SAVES / f'log_{OFFSET:06d}.txt'
shutil.rmtree(TRAIN, ignore_errors=True)
LOCK, DONE = threading.Lock(), threading.Event()

def save_progress():
    """Keeps every finished checkpoint in the notebook's output, as a compact model."""
    with LOCK:
        last = TRAIN / 'checkpoints/last'
        if not last.exists():
            return
        newest = int(last.resolve().name)
        for c in sorted((TRAIN / 'checkpoints').iterdir()):
            if c.name.isdigit() and int(c.name) <= newest:
                dest = SAVES / f'{OFFSET + int(c.name):06d}'
                if not dest.exists():
                    save_small(c / 'pretrained_model', dest)
                    print('saved', dest.name, flush=True)
                if int(c.name) < newest:
                    shutil.rmtree(c)

def keep_saving():
    while not DONE.wait(30):
        try:
            save_progress()
        except Exception as e:
            print('saving failed, will retry:', e, flush=True)

threading.Thread(target=keep_saving, daemon=True).start()
!timeout {int((HOURS + 1.5) * 3600)} {COMMON} --output_dir={TRAIN} --batch_size={BATCH} --steps={STEPS} --log_freq=100 --save_freq={SAVE_EVERY} 2>&1 | tee {LOG}
DONE.set()
save_progress()
print('saved models:', saved_steps())
if max(saved_steps(), default=0) <= OFFSET:
    raise SystemExit('No new model was saved. Read the output above for the reason.')'''

PROGRESS = r'''models = ' '.join([f'0={OLD}'] + [f'{s}={SAVES}/{s:06d}' for s in saved_steps()])
logs = ' '.join(f'--log {int(f.stem[4:])}={f}' for f in sorted(SAVES.glob('log_*.txt')))
!python -X faulthandler -m colorsort.progress {models} {logs} --out {OUT}/progress; echo "cell 5 exit code: $?"
from IPython.display import Image, display
if (OUT / 'progress/loss.png').exists():
    display(Image(str(OUT / 'progress/loss.png')))'''

CHECK = r'''M = f'{SAVES}/{saved_steps()[-1]:06d}'
!python -m colorsort.vla {M} -n 20 --every 10 --out vla_v3_every10
!python -m colorsort.vla {M} -n 20 --every 3 --videos 6 --out vla_v3_every3
for name in ('vla_v3_every10', 'vla_v3_every3'):
    if (WORK / 'runs' / name).exists():
        shutil.copytree(WORK / 'runs' / name, OUT / name, dirs_exist_ok=True)'''

RESULTS = r'''import zipfile
NAMES = [f'checkpoints_v3/{saved_steps()[-1]:06d}', 'progress', 'vla_v3_every10', 'vla_v3_every3']
with zipfile.ZipFile(OUT / 'results_v3.zip', 'w', zipfile.ZIP_STORED) as z:
    for f in sorted(f for n in NAMES for f in (OUT / n).rglob('*') if f.is_file()) + sorted(SAVES.glob('log_*.txt')):
        z.write(f, f.relative_to(OUT))
print('ALL DONE. Download results_v3.zip from the Output tab.')'''

cells = [
    ("markdown", "# Third training on Kaggle: 3,900 demos, so the VLA learns to aim on new tables\n\nIn the settings on the right: attach your private dataset (Add Input), choose **GPU T4 x2**, and turn **Internet on**.\n\n**First run cells 1 to 3** and check the output of cell 3. Then use **Save Version > Save & Run All**, which does everything by itself in the background."),
    ("markdown", "## Cell 1: setup"), ("code", SETUP),
    ("markdown", "## Cell 2: settings"), ("code", SETTINGS),
    ("markdown", "## Cell 3: speed test\nChecks the starting model's aim, times two batch sizes, then picks the settings that fit the time."), ("code", SPEED),
    ("markdown", "## Cell 4: full training (hours)"), ("code", TRAIN),
    ("markdown", "## Cell 5: loss chart and training video"), ("code", PROGRESS),
    ("markdown", "## Cell 6: score on 20 unseen layouts\nTwice: looking again every 10 moves, then every 3."), ("code", CHECK),
    ("markdown", "## Cell 7: one file to download"), ("code", RESULTS),
]


def write(cells, name):
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
              cells=[dict(cell_type=t, id=f"c{i}", metadata={}, source=s, **({"outputs": [], "execution_count": None} if t == "code" else {})) for i, (t, s) in enumerate(cells)])
    json.dump(nb, open(HERE / name, "w", encoding="utf-8"), indent=1)
    print("written", name)


if __name__ == "__main__":
    write(cells, "train_smolvla_kaggle.ipynb")
