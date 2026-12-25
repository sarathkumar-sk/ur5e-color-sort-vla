'''Writes final_test_kaggle.ipynb: the final scores of the trained VLA, on Kaggle's two free T4 GPUs.'''
from make_kaggle import SETUP, write


def swap(text, *pairs):
    for a, b in pairs:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    return text


SETUP = swap(SETUP,
    ("os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # the training uses one GPU\n", ""),
    ("runs/dataset_v3/meta/info.json", "runs/final_model/config.json"),
    ("p.parents[3]", "p.parents[2]"),
    ("colorsort_kaggle_v3*.zip", "colorsort_final*.zip"),
    ("with colorsort_kaggle_v3.zip", "with colorsort_final.zip"),
    ("OLD = f'{WORK}/runs/old_model'  # the second trained model: this training continues from it",
     "MODEL = f'{WORK}/runs/final_model'"))

QUICK = r'''!python -m colorsort.vla {MODEL} -n 2 --every 3 --seed0 500000 --out quick
!python -m colorsort.vla {MODEL} -n 1 --sort --every 3 --videos 1 --seed0 500000 --out quick_sort
if not (WORK / 'runs/quick_sort/eval.json').exists():
    raise SystemExit('The quick check failed. Read the output above for the reason.')
print('QUICK CHECK DONE')'''

FINAL = r'''N, SEED0 = 100, 1000100  # layouts never used in training or in any earlier test
BASE = f'python -m colorsort.vla {MODEL} -n {N} --every 3 --seed0 {SEED0}'
TESTS = {'final_familiar': '--videos 6', 'final_sort': '--sort --videos 10',
         'final_wordings': '--held-out --videos 4', 'final_lighting': '--visuals --videos 6'}
QUEUES = {'0': ['final_familiar', 'final_sort'], '1': ['final_wordings', 'final_lighting']}
LOGS = OUT / 'logs'
LOGS.mkdir(exist_ok=True)
codes = {}

def work(gpu):
    for name in QUEUES[gpu]:
        with open(LOGS / f'{name}.txt', 'w') as log:
            codes[name] = subprocess.run(f'timeout 14400 {BASE} {TESTS[name]} --out {name}', shell=True, stdout=log,
                                         stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu}).returncode

threads = [threading.Thread(target=work, args=(g,)) for g in QUEUES]
for t in threads:
    t.start()
while any(t.is_alive() for t in threads):
    threads[0].join(120) if threads[0].is_alive() else threads[1].join(120)
    for name in TESTS:
        f = WORK / f'runs/{name}/eval.json'
        try:
            r = json.loads(f.read_text())
            print(time.strftime('%H:%M'), name, r['successes'], 'of', r['trials'], flush=True)
        except (OSError, ValueError):
            pass  # not started, or being written right now
for name in TESTS:
    if codes.get(name):
        print(name, 'stopped early, code', codes[name])
        print((LOGS / f'{name}.txt').read_text(errors='ignore')[-2500:])'''

RESULTS = r'''import zipfile
for name in TESTS:
    d = WORK / 'runs' / name
    if not (d / 'eval.json').exists():
        print(f'{name}: NO RESULT')
        continue
    shutil.copytree(d, OUT / name, dirs_exist_ok=True)
    r = json.loads((d / 'eval.json').read_text())
    lo, hi = r['ci95']
    more = f", {r['cubes_placed']} cubes placed" if 'cubes_placed' in r else ''
    print(f"{name}: {r['successes']} of {r['trials']} ({r['rate']:.0%}, range {lo:.0%} to {hi:.0%}), {r['color_errors']} colour errors{more}")
with zipfile.ZipFile(OUT / 'results_final.zip', 'w', zipfile.ZIP_STORED) as z:
    for n in [*TESTS, 'logs']:
        for f in sorted((OUT / n).rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
print('ALL DONE. Download results_final.zip from the Output tab.')'''

write([
    ("markdown", "# Final test of the VLA\n\nNo training here. In the settings on the right: attach your private dataset with `colorsort_final.zip` (Add Input), choose **GPU T4 x2**, and turn **Internet on**.\n\nThen use **Save Version > Save & Run All**."),
    ("markdown", "## Cell 1: setup"), ("code", SETUP.replace("import glob, os,", "import glob, json, os,")),
    ("markdown", "## Cell 2: quick check"), ("code", QUICK),
    ("markdown", "## Cell 3: the four final tests\n100 new layouts each, two tests at a time:\n- **familiar**: wordings used in training\n- **wordings**: sentences never used in training\n- **lighting**: changed light, shades and camera position\n- **sort**: all three cubes, one after another, on every table"), ("code", FINAL),
    ("markdown", "## Cell 4: scores and one file to download"), ("code", RESULTS),
], "final_test_kaggle.ipynb")
