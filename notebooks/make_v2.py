"""Writes train_smolvla_v2.ipynb: second training, with the vision part unfrozen and more demos."""
import json
from pathlib import Path

HERE = Path(__file__).parent
HELPER = r'''import re, sys, threading, time
sys.path.insert(0, '/content/colorsort/src')
from colorsort.progress import save_small
TRAIN, DRIVE = Path('/content/train_v2'), Path(SAVE, 'checkpoints_v2')
DRIVE.mkdir(parents=True, exist_ok=True)
LOCK = threading.Lock()

def saved_steps():
    return sorted(int(c.name) for c in DRIVE.iterdir() if c.name.isdigit())

OFFSET = max(saved_steps(), default=0)  # steps already done before a disconnect
START = str(DRIVE / f'{OFFSET:06d}') if OFFSET else OLD
LOG = Path(f'/content/log_{OFFSET:06d}.txt')

def save_progress():
    """Copies the log and every finished checkpoint to Drive, as compact models."""
    with LOCK:
        if LOG.exists():
            shutil.copy(LOG, DRIVE / LOG.name)
        last = TRAIN / 'checkpoints/last'
        if not last.exists():
            return
        newest = int(last.resolve().name)
        for c in sorted((TRAIN / 'checkpoints').iterdir()):
            if c.name.isdigit() and int(c.name) <= newest:
                dest = DRIVE / f'{OFFSET + int(c.name):06d}'
                if not dest.exists():
                    save_small(c / 'pretrained_model', dest)
                    print('saved to Drive:', dest.name, flush=True)
                if int(c.name) < newest:
                    shutil.rmtree(c)  # already on Drive: frees Colab's disk

def keep_saving():
    while True:
        try:
            save_progress()
        except Exception as e:
            print('saving to Drive failed, will retry:', e, flush=True)
        time.sleep(30)

if not any(t.name == 'saver' for t in threading.enumerate()):
    threading.Thread(target=keep_saving, name='saver', daemon=True).start()
print('ready. Steps already done:', OFFSET)'''

SETUP = r'''!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
import os, shutil
from pathlib import Path
SAVE = '/content/drive/MyDrive/colorsort'
os.makedirs(SAVE, exist_ok=True)
!unzip -q -o /content/drive/MyDrive/colorsort_cloud_v2.zip -d /content/colorsort
%cd /content/colorsort
!pip install -q "lerobot[dataset,smolvla]==0.7.1" "mujoco==4.2.0" "stable-baselines3==2.9.2" "imageio[ffmpeg]"
os.environ['PYTHONPATH'] = '/content/colorsort/src'
os.environ['MUJOCO_GL'] = 'egl'
OLD = '/content/old_model'  # the first trained model: the second training continues from it
if not Path(OLD, 'model.safetensors').exists():
    done = [c for c in Path(SAVE, 'checkpoints').iterdir() if c.name.isdigit() and (c / 'pretrained_model/model.safetensors').exists()]
    newest = max(done, key=lambda c: int(c.name))
    print('continuing from the first training, step', int(newest.name))
    shutil.copytree(newest / 'pretrained_model', OLD, dirs_exist_ok=True)
!python -c "import torch, colorsort.aim, colorsort.vla; print('colorsort ready, GPU:', torch.cuda.is_available())"'''

SETTINGS = r'''COMMON = ' '.join([
    'python -m colorsort.train_vla',
    f'--policy.path={OLD}',
    '--policy.push_to_hub=false',
    '--policy.device=cuda',
    '--policy.freeze_vision_encoder=false',
    '--policy.train_expert_only=false',
    '--policy.optimizer_lr=5e-5',
    '--dataset.repo_id=local/ur5e_color_sort',
    '--dataset.root=/content/colorsort/runs/dataset_v2',
    '--accelerator.mixed_precision=fp16',
    '--trackio.enable=false',
    '--env_eval_freq=0',
    '--num_workers=2',
    """--rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'""",
])
print('settings ready')'''

SPEED = r'''!python -m colorsort.aim {OLD}
for b in (8, 16):
    print('BATCH', b)
    !rm -rf /content/speed
    !{COMMON} --output_dir=/content/speed --batch_size={b} --steps=30 --log_freq=10 --save_checkpoint=false 2>&1 | grep -E "step:|Error|error|learnable"'''

TRAIN = r'''BATCH, STEPS, SAVE_EVERY = 8, 12000, 3000  # placeholder: set from the speed test
if TRAIN.exists() and not (TRAIN / 'checkpoints').exists():
    shutil.rmtree(TRAIN)  # left over from a start that failed before its first save
GO = COMMON.replace(f'--policy.path={OLD}', f'--policy.path={START}')
!{GO} --output_dir={TRAIN} --batch_size={BATCH} --steps={STEPS - OFFSET} --log_freq=100 --save_freq={SAVE_EVERY} 2>&1 | tee {LOG}
save_progress()'''

PROGRESS = r'''models = ' '.join([f'0={OLD}'] + [f'{s}={DRIVE}/{s:06d}' for s in saved_steps()])
logs = ' '.join(f'--log {int(f.stem[4:])}={f}' for f in sorted(DRIVE.glob('log_*.txt')))
!python -m colorsort.progress {models} {logs} --out /content/progress && cp -r /content/progress {SAVE}/
from IPython.display import Image, Video, display
display(Image('/content/progress/loss.png'), Video('/content/progress/training_progress.mp4', embed=True))'''

CHECK = r'''M = f'{DRIVE}/{saved_steps()[-1]:06d}'
!python -m colorsort.vla {M} -n 20 --videos 6 --out vla_v2_check && cp -r runs/vla_v2_check {SAVE}/'''

cells = [
    ("markdown", "# Second training: teach the VLA to see precisely\n\nUpload `colorsort_cloud_v2.zip` to the top folder of your Drive, choose the **T4 GPU**, and run the cells in order. Nothing is published."),
    ("code", SETUP),
    ("markdown", "## 1. Speed test\nFirst checks the old model's aim, then times the new training at two batch sizes. **Check the output before going on.**"),
    ("code", SETTINGS),
    ("code", SPEED),
    ("markdown", "## 2. Full training\n**First set the batch size and number of steps from the speed test.** Run the helper cell first."),
    ("code", HELPER),
    ("code", TRAIN),
    ("markdown", "If Colab disconnects, run the setup cell, the settings cell, the helper cell and the training cell again. It continues from the newest save."),
    ("markdown", "## 3. Watch the training\nMakes the loss chart and one video of the arm on the same table, before training and after each save."),
    ("code", PROGRESS),
    ("markdown", "## 4. Score the new model on 20 unseen layouts"),
    ("code", CHECK),
]
nb = dict(nbformat=4, nbformat_minor=5, metadata={"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"gpuType": "T4"}},
          cells=[dict(cell_type=t, id=f"c{i}", metadata={}, source=s, **({"outputs": [], "execution_count": None} if t == "code" else {})) for i, (t, s) in enumerate(cells)])
json.dump(nb, open(HERE / "train_smolvla_v2.ipynb", "w", encoding="utf-8"), indent=1)
print("written")
