# Unified Multimodal Synthesis

A brain tumor MRI study uses four kinds of scan: T1, T2, T1CE and FLAIR. This project rebuilds the ones that are missing, then marks the tumor. Both networks run in the visitor's browser, so uploaded scans never leave their computer.

For research and teaching only. It is not a medical device.

## Run the website

You need [Node.js](https://nodejs.org) 20.19 or newer.

```
cd web
npm install
npm run dev
```

Open the address it prints. The trained models are already in `web/public`.

## Results

Dice overlap with the expert outlines, averaged over 40 test patients the models never saw:

| Scans | Whole tumor | Core | Enhancing |
|---|---|---|---|
| All four | 90% (87%) | 80% (78%) | 75% (70%) |
| T1CE missing and rebuilt | 90% (83%) | 70% (34%) | 46% (15%) |
| FLAIR missing and rebuilt | 87% (83%) | 79% (76%) | 77% (71%) |

Version 1 is in brackets, on the same patients. With scans missing, version 1 was scored on every second slice and version 2 on all of them.

A rebuilt T1CE scan still does not replace a real one: the enhancing tumor is often wrong without it.

**Does rebuilding help?** A tumor model trained to work around blank scans, without rebuilding them, does about as well: 85 / 73 / 55% averaged over the 14 missing-scan cases, against 85 / 70 / 57% with rebuilding. Both had the same training time, but the rebuilding one is slower to train and got fewer passes over the data.

**Size ranges.** The site gives a range for the true tumor size, meant to hold for 90% of patients. It is measured on 50 separate patients, again for each set of scans (split conformal prediction). On the test patients it held 90% of the time over all tumor parts and sets of scans. For the enhancing tumor without T1CE it held 91% of the time, against 60% for the usual single range measured with all scans. Many ranges are wide, and the site says so when one is too wide to rely on.

**Which scan next?** The advice is the scan with the smallest expected size error on those 50 patients. In the 10 cases with a choice, it was also the best one on the test patients in 9.

**Do not use** the `real` rows in `training/weights2/ranges.json`. That model only ever saw the "scan is real" flags switched on and was then tested with some off, so its low scores with missing scans do not say anything about rebuilt scans.

## Train again

Version 2, which the site uses:

1. Upload `training/kaggle_train_v2.ipynb` to Kaggle with the same settings as below and run it (about 7 hours).
2. Unzip `site_files_v2.zip` and copy its `weights` files to `training/weights2`.
3. In `training`, run `python export_web2.py weights2 weights/test_results.json ../web/public`. It needs `torch`, `onnx`, `onnxruntime`, `nibabel` and `pillow`.

Version 1, which also makes the demo patients:

1. Upload `training/kaggle_train.ipynb` to Kaggle (**Create > New Notebook > File > Import Notebook**).
2. Check the right-hand panel: **GPU T4 x2**, **Internet on**, and the dataset `brain-tumor-segmentation-brats-2019` under Input.
3. **Save Version > Save & Run All (Commit)**. You can close the page while it runs.
4. Download `site_files.zip` from the finished version's **Output** tab.
5. Unzip it into `web/public`, replacing the old files. Move its `weights` folder to `training/weights`. Reload the site.

## What is in here

| Path | What it is |
|---|---|
| `brats-utils.ipynb` | The original Kaggle experiments |
| `training/models.py` | The generator and the U-Net, with the same layers as the notebook |
| `training/prepare_data.py` | Turns patients into training slices and splits them by patient |
| `training/train.py` | Trains either model |
| `training/evaluate.py` | Scores both on unseen patients, for every combination of missing scans |
| `training/export_web.py` | Exports the models and demo patients for the site |
| `training/build_notebook.py` | Rebuilds `kaggle_train.ipynb` after a script changes |
| `training/*2.py`, `training/ranges.py` | The same steps for version 2, plus the size ranges |
| `training/predict2.py` | Runs version 2 on one patient in Python |
| `training/weights2/` | Version 2's weights, measurements and ranges |
| `web/` | The website (Vite, three.js, ONNX Runtime Web) |

## How it works

1. Each scan is cropped to 192 x 192, limited to the central 96 slices, and divided by the brightness of normal brain in that scan. Each slice goes in with its two neighbours.
2. The generator encodes the scans that are available, fuses them at four scales (strongest response plus attention), and decodes all four. Only the missing ones are used.
3. The U-Net reads the four scans, is told which ones are real, and labels each pixel as background, tumor core, swelling (edema) or enhancing tumor.
4. If less than 0.5 ml of enhancing tumor is marked in the whole brain, it is relabelled as core, because so little is usually a false alarm. The limit was chosen on 45 patients outside the training and test groups, and version 2's 20 validation patients led to the same one. A very small real one is lost.

## Differences from the original notebook

This describes version 1. Its layers are unchanged. The training was changed so that the scores can be trusted:

- Patients are split into training, validation and test groups. The notebook measured its scores on the patients it trained on.
- The similarity (SSIM) loss now affects training. In the notebook it was detached, so it had no effect.
- Slices come from the central 96 instead of the central 32, so more of each tumor is seen.
- The learning rate starts higher and falls over time, and images are flipped left to right at random.
- The VGG loss is applied to one missing scan per step instead of all four, which is much faster.

One property of the original design is kept in version 1 and fixed in version 2: the generator defines fusion at three scales, but its decoders only read the deepest one.

## Tests

```
cd web
npm test                                        # file reading, orientation, measurements
node tests/site.e2e.mjs <url> full ref.bin      # browser prediction compared with Python
```

`training/predict2.py` makes `ref.bin`. The other parts are `missing` (with T1CE switched off) and `upload`.

Data: [BraTS 2019](https://www.kaggle.com/datasets/aryashah2k/brain-tumor-segmentation-brats-2019). Check the original BraTS terms before putting patient scans on a public website.
