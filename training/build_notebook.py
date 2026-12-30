"""Build kaggle_train.ipynb from the scripts in this folder, so there is one source of truth.

    python build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(True)}


cells = [md("""
# Train the scan generator and the tumor U-Net

1. In the right-hand panel set **Accelerator** to **GPU T4 x2** and **Internet** to **On**.
2. If no dataset is listed under **Input**, add **brain-tumor-segmentation-brats-2019** by *aryashah2k*.
3. Press **Save Version**, choose **Save & Run All (Commit)**, then **Save**. You can close the page while it runs.
4. When it has finished, open the version's **Output** tab and download **site_files.zip**.
"""), code("""
# Checks everything first, so a wrong setting fails now and not after an hour
import glob, os, subprocess, sys, time
import torch

n_gpu = torch.cuda.device_count()
assert n_gpu, "No GPU. Set Accelerator to 'GPU T4 x2' in the right-hand panel, then run again."
for i in range(n_gpu):
    torch.zeros(8, device=f"cuda:{i}").add_(1).sum().item()      # fails here if PyTorch does not support this GPU
    print("GPU", i, torch.cuda.get_device_name(i))

found = [d for d in glob.glob("/kaggle/input/**/HGG", recursive=True) if os.path.isdir(d)]
assert found, "Dataset not found. Use Add Input and add 'brain-tumor-segmentation-brats-2019' by aryashah2k."
ROOT = os.path.dirname(found[0])
print("dataset:", ROOT)

DATA, CODE, OUT = "/tmp/brats", "/kaggle/working/code", "/kaggle/working/weights"
SITE = "/kaggle/working/site"
for d in (DATA, CODE, OUT, SITE):
    os.makedirs(d, exist_ok=True)

def sh(cmd, **kw):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)

sh(f"{sys.executable} -m pip install -q onnx onnxruntime nibabel")
VGG = "/tmp/vgg16-397923af.pth"
if not os.path.exists(VGG):
    sh(f"wget -q -O {VGG} https://download.pytorch.org/models/vgg16-397923af.pth")
print("ready")
""")]

for name in ("models.py", "prepare_data.py", "train.py", "evaluate.py", "export_web.py"):
    cells.append(code(f"%%writefile /kaggle/working/code/{name}\n" + (HERE / name).read_text(encoding="utf-8")))

cells += [md("""
## Prepare the patients

250 for training, 20 for choosing the best checkpoint and 40 for the final test. No patient is in two groups.
"""), code("""
sh(f"{sys.executable} prepare_data.py {DATA} --local {ROOT} --train 250 --val 20 --test 40 --workers 4", cwd=CODE)
"""), md("""
## Rehearsal

Runs every later step once with almost no training, so a problem shows up now and not after the long run. The scores printed here mean nothing.
"""), code("""
PRE = "/tmp/rehearsal"
for task, extra in (("seg", ""), ("synth", f"--vgg {VGG}")):
    sh(f"{sys.executable} -u train.py {task} {DATA} {PRE} --minutes 0.2 --samples 240 --batch 16 {extra}", cwd=CODE)
sh(f"{sys.executable} -u evaluate.py {DATA} {PRE} {PRE}/test_results.json --stride 16 --batch 24 --limit 2", cwd=CODE)
sh(f"{sys.executable} -u export_web.py {DATA} {PRE} /tmp/rehearsal_site", cwd=CODE)
print("Rehearsal passed")
"""), md("""
## Train both models

Each model has a fixed time budget. With two GPUs they train side by side, with one they take turns.
Progress is saved after every epoch. If a run crashes it is restarted from there, up to three times.
"""), code("""
SEG = f"{sys.executable} -u train.py seg {DATA} {OUT} --minutes 60 --samples 9600 --batch 24"
GEN = f"{sys.executable} -u train.py synth {DATA} {OUT} --minutes 90 --samples 4800 --batch 16 --vgg {VGG}"

def train(jobs):
    # jobs: (command, gpu, log file). Runs them together and prints their logs.
    def start(cmd, gpu, log):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        return subprocess.Popen(cmd, shell=True, cwd=CODE, env=env,
                                stdout=open(log, "a"), stderr=subprocess.STDOUT)

    run = [{"job": j, "p": start(*j), "seen": 0, "restarts": 0} for j in jobs]
    while run:
        time.sleep(15)
        for r in list(run):
            code = r["p"].poll()
            text = open(r["job"][2]).read()
            print(text[r["seen"]:], end="", flush=True)
            r["seen"] = len(text)
            if code is None:
                continue
            if code == 0:
                run.remove(r)
            elif r["restarts"] < 3:
                r["restarts"] += 1
                print(f"--- stopped with code {code}; restarting from the last saved epoch", flush=True)
                r["p"] = start(*r["job"])
            else:
                raise RuntimeError(f"Training kept failing, see the log above: {r['job'][0]}")

if n_gpu > 1:
    train([(SEG, 0, "/tmp/seg.log"), (GEN, 1, "/tmp/synth.log")])
else:
    train([(SEG, 0, "/tmp/seg.log")])
    train([(GEN, 0, "/tmp/synth.log")])
"""), md("""
## Score on the 40 unseen patients and pack the files for the website
"""), code("""
sh(f"{sys.executable} -u evaluate.py {DATA} {OUT} {OUT}/test_results.json --stride 2 --batch 24", cwd=CODE)
sh(f"{sys.executable} -u export_web.py {DATA} {OUT} {SITE}", cwd=CODE)
"""), code("""
import shutil
os.makedirs(f"{SITE}/weights", exist_ok=True)
for f in ("seg_best.pt", "synth_best.pt", "test_results.json", "seg_history.json", "synth_history.json"):
    shutil.copy(f"{OUT}/{f}", f"{SITE}/weights/{f}")
shutil.make_archive("/kaggle/working/site_files", "zip", SITE)
print(f"DONE. Download site_files.zip ({os.path.getsize('/kaggle/working/site_files.zip') / 1e6:.0f} MB) from the Output tab.")
""")]

old = json.loads((HERE.parent / "brats-utils.ipynb").read_text(encoding="utf-8"))["metadata"]
meta = {"kernelspec": old["kernelspec"], "language_info": {"name": "python"},
        "kaggle": {**old["kaggle"], "isGpuEnabled": True, "isInternetEnabled": True}}
out = HERE / "kaggle_train.ipynb"
out.write_text(json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 4}, indent=1),
               encoding="utf-8")
print(out.name, f"{out.stat().st_size / 1e3:.0f} KB,", len(cells), "cells")
