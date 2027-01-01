"""Build kaggle_train_v2.ipynb from the scripts in this folder.

    python build_notebook2.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(True)}


OLD_TEST = [p["id"] for p in json.loads((HERE / "weights" / "test_results.json").read_text())["per_patient"]]

cells = [md("""
# Version 2: better models, and honest size ranges

1. In the right-hand panel set **Accelerator** to **GPU T4 x2** and **Internet** to **On**.
2. If no dataset is listed under **Input**, add **brain-tumor-segmentation-brats-2019** by *aryashah2k*.
3. Press **Save Version**, choose **Save & Run All (Commit)**, then **Save**. You can close the page. It runs for about 7 hours.
4. When it has finished, open the version's **Output** tab and download **site_files_v2.zip**.
"""), code("""
# Checks everything first, so a wrong setting fails now and not after hours
import glob, json, os, shutil, subprocess, sys, time
import torch

n_gpu = torch.cuda.device_count()
assert n_gpu == 2, f"Found {n_gpu} GPU. Set Accelerator to 'GPU T4 x2' in the right-hand panel, then run again."
for i in range(n_gpu):
    torch.zeros(8, device=f"cuda:{i}").add_(1).sum().item()
    print("GPU", i, torch.cuda.get_device_name(i))

found = [d for d in glob.glob("/kaggle/input/**/HGG", recursive=True) if os.path.isdir(d)]
assert found, "Dataset not found. Use Add Input and add 'brain-tumor-segmentation-brats-2019' by aryashah2k."
ROOT = os.path.dirname(found[0])
DATA, CODE, OUT, SITE = "/tmp/brats2", "/kaggle/working/code", "/kaggle/working/weights", "/kaggle/working/site"
for d in (DATA, CODE, OUT, SITE):
    os.makedirs(d, exist_ok=True)

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=CODE)

sh(f"{sys.executable} -m pip install -q onnx onnxruntime nibabel")
VGG = "/tmp/vgg16-397923af.pth"
if not os.path.exists(VGG):
    sh(f"wget -q -O {VGG} https://download.pytorch.org/models/vgg16-397923af.pth")
PY = f"{sys.executable} -u"
print("ready")
""")]

for name in ("models.py", "train.py", "prepare_data.py", "export_web.py",
             "models2.py", "prepare2.py", "train2.py", "evaluate2.py", "ranges.py", "export2.py"):
    cells.append(code(f"%%writefile /kaggle/working/code/{name}\n" + (HERE / name).read_text(encoding="utf-8")))

cells += [md("""
## Prepare the patients

225 for training, 50 for measuring the size ranges, 20 for choosing checkpoints and 40 for the final test. No patient is in two groups, and the 40 test patients are the same as in version 1.
"""), code(f"""
json.dump({json.dumps(OLD_TEST)}, open("/tmp/v1_test.json", "w"))
""" + """
sh(f"{PY} prepare2.py {DATA} {ROOT} --same-test-as /tmp/v1_test.json")
"""), md("""
## Rehearsal

Runs every later step once with almost no training. The scores printed here mean nothing.
"""), code("""
PRE = "/tmp/rehearsal2"
quick = "--minutes 0.3 --samples 480 --limit 2"
sh(f"{PY} train2.py synth {DATA} {PRE} {quick} --vgg {VGG} --batch 16")
for missing, name in (("rebuild", "seg"), ("blank", "seg_blank"), ("none", "seg_real")):
    sh(f"{PY} train2.py seg {DATA} {PRE} {quick} --missing {missing} --name {name}")
sh(f"{PY} evaluate2.py {DATA} {PRE} {PRE}/measure.json --limit 2")
sh(f"{PY} ranges.py {PRE}/measure.json {PRE}/ranges.json")
sh(f"{PY} export2.py {PRE} {PRE}/models")
print("Rehearsal passed")
"""), md("""
## Train four models

Each gets 150 minutes of training, two at a time.

| GPU | First | Then |
|---|---|---|
| 1 | Generator | Tumor model trained on rebuilt scans (the main model) |
| 2 | Tumor model trained on blanks (the fair comparison) | Tumor model trained on complete sets only |

Progress is saved after every epoch. A run that crashes is restarted from there, up to three times.
"""), code("""
def job(rest, name):
    return f"{PY} train2.py {rest} --minutes 150", f"/tmp/{name}.log"

queues = [
    [job(f"synth {DATA} {OUT} --vgg {VGG} --batch 16", "synth"),
     job(f"seg {DATA} {OUT} --missing rebuild --name seg", "seg")],
    [job(f"seg {DATA} {OUT} --missing blank --name seg_blank", "seg_blank"),
     job(f"seg {DATA} {OUT} --missing none --name seg_real", "seg_real")],
]

def train(queues, every=20):
    # One queue per GPU. Runs each queue in order and prints the logs.
    def start(gpu, cmd, log):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        return subprocess.Popen(cmd, shell=True, cwd=CODE, env=env, stdout=open(log, "a"), stderr=subprocess.STDOUT)

    run = [{"gpu": g, "left": list(q[1:]), "job": q[0], "p": start(g, *q[0]), "seen": 0, "again": 0}
           for g, q in enumerate(queues)]
    while run:
        time.sleep(every)
        for r in list(run):
            state = r["p"].poll()
            text = open(r["job"][1]).read()
            print(text[r["seen"]:], end="", flush=True)
            r["seen"] = len(text)
            if state is None:
                continue
            if state == 0 and not r["left"]:
                run.remove(r)
            elif state == 0:
                r.update(job=r["left"].pop(0), seen=0, again=0)
                r["p"] = start(r["gpu"], *r["job"])
            elif r["again"] < 3:
                r["again"] += 1
                print(f"--- stopped with code {state}; restarting from the last saved epoch", flush=True)
                r["p"] = start(r["gpu"], *r["job"])
            else:
                for other in run:
                    if other["p"].poll() is None:
                        other["p"].terminate()
                raise RuntimeError(f"Training kept failing, see the log above: {r['job'][0]}")

train(queues)
"""), md("""
## Measure, work out the size ranges, and pack the files
"""), code("""
sh(f"{PY} evaluate2.py {DATA} {OUT} {OUT}/measure.json")
sh(f"{PY} ranges.py {OUT}/measure.json {OUT}/ranges.json")
sh(f"{PY} export2.py {OUT} {SITE}/models")
"""), code("""
os.makedirs(f"{SITE}/weights", exist_ok=True)
for n in ("synth", "seg", "seg_blank", "seg_real"):
    for end in ("best.pt", "history.json"):
        shutil.copy(f"{OUT}/{n}_{end}", f"{SITE}/weights/")
for f in (f"{OUT}/measure.json", f"{OUT}/ranges.json", f"{DATA}/split.json"):
    shutil.copy(f, f"{SITE}/weights/")
shutil.make_archive("/kaggle/working/site_files_v2", "zip", SITE)
print(f"DONE. Download site_files_v2.zip ({os.path.getsize('/kaggle/working/site_files_v2.zip') / 1e6:.0f} MB) from the Output tab.")
""")]

old = json.loads((HERE.parent / "brats-utils.ipynb").read_text(encoding="utf-8"))["metadata"]
meta = {"kernelspec": old["kernelspec"], "language_info": {"name": "python"},
        "kaggle": {**old["kaggle"], "accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}}
out = HERE / "kaggle_train_v2.ipynb"
out.write_text(json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 4}, indent=1),
               encoding="utf-8")
print(out.name, f"{out.stat().st_size / 1e3:.0f} KB,", len(cells), "cells,", len(OLD_TEST), "test ids")
