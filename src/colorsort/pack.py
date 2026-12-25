"""Zips the code, robot models and dataset for the cloud notebook."""
import argparse
import tempfile
import zipfile
from pathlib import Path

from . import config as C
from .progress import save_small


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="dataset", help="'none' packs no demos")
    p.add_argument("--out", default="colorsort_cloud.zip")
    p.add_argument("--model", help="also pack this trained model with 16-bit weights")
    p.add_argument("--model-name", default="old_model", help="its folder name inside runs/")
    a = p.parse_args()
    data = None if a.dataset == "none" else C.RUNS / a.dataset
    assert data is None or (data / "meta" / "info.json").exists(), "record the dataset first"
    out = C.RUNS / a.out
    folders = [C.ROOT / "src", C.MENAGERIE] + ([data] if data else [])
    files = [C.ROOT / "pyproject.toml"] + [f for d in folders for f in sorted(d.rglob("*")) if f.is_file()]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if "__pycache__" not in f.parts and ".egg-info" not in str(f):
                z.write(f, f.relative_to(C.ROOT))
        if a.model:
            with tempfile.TemporaryDirectory(dir=C.RUNS) as tmp:
                small = Path(tmp) / "old_model"
                save_small(a.model, small)
                for f in sorted(small.rglob("*")):
                    if f.is_file():
                        z.write(f, Path("runs") / a.model_name / f.relative_to(small), zipfile.ZIP_STORED)
    print(out, f"{out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
