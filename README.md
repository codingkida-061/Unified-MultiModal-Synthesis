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
| All four | 87% | 78% | 70% |
| T1CE missing and rebuilt | 83% | 34% | 15% |
| FLAIR missing and rebuilt | 83% | 76% | 71% |

A rebuilt T1CE scan does not replace a real one: the core and enhancing tumor are mostly lost without it.

## Train again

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
| `web/` | The website (Vite, three.js, ONNX Runtime Web) |

## How it works

1. Each scan is cropped to 192 x 192, limited to the central 96 slices, and scaled to 0–1 per slice.
2. The generator encodes the scans that are available, fuses them (strongest response plus attention), and decodes all four. Only the missing ones are used.
3. The U-Net reads the four scans and labels each pixel as background, tumor core, swelling (edema) or enhancing tumor.
4. If less than 0.5 ml of enhancing tumor is marked in the whole brain, it is relabelled as core, because so little is usually a false alarm. The limit was chosen on 45 patients outside the training and test groups. A very small real one is lost.

## Differences from the original notebook

The layers are unchanged. The training was changed so that the scores can be trusted:

- Patients are split into training, validation and test groups. The notebook measured its scores on the patients it trained on.
- The similarity (SSIM) loss now affects training. In the notebook it was detached, so it had no effect.
- Slices come from the central 96 instead of the central 32, so more of each tumor is seen.
- The learning rate starts higher and falls over time, and images are flipped left to right at random.
- The VGG loss is applied to one missing scan per step instead of all four, which is much faster.

One property of the original design is kept: the generator defines fusion at three scales, but its decoders only read the deepest one.

## Tests

```
cd web
npm test                                        # file reading, orientation, measurements
node tests/site.e2e.mjs <url> full ref.bin      # browser prediction compared with Python
```

`training/reference_mask.py` makes `ref.bin`. The other parts are `missing` (with T1CE switched off) and `upload`.

Data: [BraTS 2019](https://www.kaggle.com/datasets/aryashah2k/brain-tumor-segmentation-brats-2019). Check the original BraTS terms before putting patient scans on a public website.
