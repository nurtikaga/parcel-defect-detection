# DSSC5113 · Option B · When do synthetic defects help?

**Research question.** At what share of synthetic data does detection of real parcel damage improve, and when does it start to hurt?

**Hypotheses, written before each experiment.**
- Experiment 1 (small CNN): more natural SDXL defects may raise recall at 50%; at 75% synthetic images may crowd out the variety of real damage.
- Experiment 2 (pretrained networks): pretrained backbones will raise baseline recall well above the 18% of the small CNN; the 50% SDXL mix will help on tears and wet stains; at 75% synthetic data will start to hurt.

**Main metric.** Recall on real damaged test photos at the threshold that gives 5% false alarms on intact validation photos. The actual false-alarm rate (FPR) on intact test photos is reported next to it. **Confidence interval:** paired bootstrap over the same 17 damaged test boxes (10,000 resamples); all photos of one box are resampled together.

## Main result

Main comparison, fixed on validation before the test: **ViT-Tiny, 50% SDXL against the real-only baseline.**

| ViT-Tiny on the personal test set | Recall (mean ± SD, 3 seeds) | FPR on intact test photos |
|---|---:|---:|
| 0% synthetic (baseline) | 44.0% ± 4.7 | 9.8% |
| 50% SDXL | 57.5% ± 7.3 | 14.9% |

Paired difference **+13.5 pp, 95% CI [+5.8, +21.2]** over 17 damaged boxes. The interval excludes zero, so on these boxes the 50% mix finds more real damage than the baseline. It also raises false alarms: the threshold set at 5% FPR on web images gives 9.8–14.9% FPR on phone photos. Part of the recall gain may therefore come from higher scores on all photos, not only on damaged ones.

At 75% synthetic data, recall drops below the 50% mix for all three architectures and below the baseline for ViT-Tiny and EfficientNet-B0 (full table below). SDXL defects beat classical augmentation of the same size for ResNet-18 and EfficientNet-B0, but for ViT-Tiny the difference is +5.3 pp with a 95% CI of [−3.6, +13.5], which includes zero.

## Repository structure

```
├── README.md
├── requirements.txt                 pinned versions
├── test_manifest.csv                manual labels of the personal test set (frozen in 1e46a16)
├── data/
│   ├── test/                        personal test set: 127 phone photos with EXIF (frozen in 0e7423b)
│   ├── train/  val/                 public Roboflow images, 150 + 150
│   ├── manifest.csv                 train/val labels, defect types, group IDs, sources
│   ├── SOURCE_ATTRIBUTION.md        sources, licence, labeling rules
│   ├── synthetic/sdxl/              150 SDXL defects (training only), masks, manifest with recipes
│   ├── synthetic/classical_50/      classical augmentation control
│   └── annotations/                 faces.csv, regions.json, review_decisions.csv (generation inputs and selection)
├── src/
│   ├── pretrained.py                models, letterbox input, fine-tuning, learning curves
│   ├── arch_experiment.py           experiment 2: run plan, locked selection, single test evaluation
│   ├── classifier.py  experiment.py experiment 1 and shared helpers (data checks, threshold, metrics, bootstrap)
│   ├── inpaint.py  guided.py  review_data.py  download_model.py   SDXL generation, selection, regeneration
│   ├── controls.py                  classical augmentation control
│   ├── figures.py                   figures of experiment 1
│   ├── check_test_manifest.py       validation of test_manifest.csv
│   ├── predict.py                   one-command inference demo
│   ├── download_weights.py          downloads and verifies the trained weights
│   └── analyze_test.py              recomputes every test number from the saved predictions
├── notebooks/
│   ├── 01_small_cnn.ipynb           experiment 1, executed
│   └── 02_pretrained.ipynb          experiment 2, executed: training logs, val tables, curves, test, demo
└── results/
    ├── 01_small_cnn/                experiment 1: per-run JSON/CSV, weights, log, figures
    └── 02_pretrained_226f0e299637/  experiment 2: config, log, locked selection, curves, per-run files, test/
```

| Required item | Where |
|---|---|
| Code | `src/` |
| Configs | `results/02_pretrained_226f0e299637/config.json`, `results/01_small_cnn/config.json`, locked choices in `results/02_pretrained_226f0e299637/locked_validation_selection.json` |
| Pinned requirements | `requirements.txt` |
| Experiment log | `results/02_pretrained_226f0e299637/experiment_log.csv` (36 runs), `results/01_small_cnn/experiment_log.csv` (12 runs), `results/01_small_cnn/generation_log.csv` (SDXL batches) |
| Saved test-set predictions | `results/02_pretrained_226f0e299637/test/`: `predictions.csv` (127 photos × 36 models), `summary.csv`, `paired_bootstrap.json`, `fpr_by_box_group.csv` |
| Own test set | `data/test/` and `test_manifest.csv` |
| Trained weights | [GitHub release](https://github.com/nurtikaga/parcel-defect-detection/releases/tag/Trained_weights) (`weights_226f0e299637.zip`, 953 MB), fetched and checked by `src/download_weights.py`; experiment-1 weights are in `results/01_small_cnn/*.pt` |
| Inference demo | `python src/predict.py <photo>` or the last cell of `notebooks/02_pretrained.ipynb` |

## Quick start

```
python -m venv .venv
.venv\Scripts\activate                     # Linux/macOS: source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python src/download_weights.py             # 36 classifiers, 953 MB, SHA-256 checked
python src/predict.py data/test/damaged/IMG_1521.JPG data/test/intact/IMG_1499.JPG
```

`predict.py` uses the locked main model (ViT-Tiny, 50% SDXL, seed 5113) and its validation threshold by default. Other models: `--arch resnet18 --condition real_0 --seed 5114`. The demo runs on CPU too.

Reproduce every test number from the saved predictions, without models: `python src/analyze_test.py`. It recomputes recall and FPR per condition, the FPR split by box group and the main bootstrap interval, and checks that the interval matches `paired_bootstrap.json`.

## Data

### Training and validation

300 public images from two Roboflow datasets (CC BY 4.0): 100 intact and 50 damaged per split, with the damaged class split into dent 13, tear 13, wet stain 12, crushed corner 12. Photo series of the same parcel are kept in one split by group ID. Sources, labeling rules and changes are in `data/SOURCE_ATTRIBUTION.md`.

### Synthetic defects (training only)

- 150 PNGs, all marked `is_synthetic=1` in `data/synthetic/sdxl/manifest.csv`, selected from 390 candidates. They use 65 train frames: 41 defects transferred to an intact box, 109 variants of an existing defect.
- Generator: [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1), fixed revision 115134f363124c53c7d878647567d04daf26e41e. A real train defect patch sets the shape; SDXL repaints texture and edges inside a mask.
- A text-only pilot batch was rejected: the defect shape was weak or replaced by a colour change.
- Selection criteria: readable subtype, geometry, texture continuity, natural surrounding. Val and test data were not used for selection. Every pixel outside the mask is checked to equal the source.
- The 50% mix adds the first 50 images (13/13/12/12 by type), the 75% mix adds all 150. The smaller set is part of the larger one.

### Personal test set

#### Collection

- 127 box photos in data/test: 69 damaged and 58 intact. The author took all photos with an iPhone 16 Pro on 20.12.2026 between 13:14 and 18:08.
- EXIF is kept: phone model and capture time. The files contain no GPS coordinates.
- The photos contain no names, addresses, phone numbers or order numbers. Stickers carry product information only.
- Photos were taken in several places: a metal table, a table with a colourful banner, a carpet and a wooden floor. Light and angle vary.
- No test photo appears in train/val, and the test set contains no synthetic images. The absence of exact duplicates with train/val is checked by SHA-256 during evaluation.
- The photos entered the repository in commit 0e7423b and the manual labels in commit 1e46a16, before any pretrained model was trained. Neither has changed since.

#### Labels in test_manifest.csv

| Column | Rule |
|---|---|
| file | path relative to data/test |
| label | intact or damaged; matches the folder |
| defect_type | for damaged one of dent, tear, wet_stain, crushed_corner; empty for intact |
| box_id | physical box number; all photos of one box share it |

The defect types follow the train/val definitions in data/SOURCE_ATTRIBUTION.md: an indentation, a break in the material, a moisture stain, a deformation of a corner or the adjoining edge. `python src/check_test_manifest.py` validates the file.

**The label describes the visible side, not the whole box.** If a photo shows no defect, it is labeled intact, even when the box is damaged on another side. The model is thus judged on what is actually in the frame. Such a photo gets the same box_id as the damaged photos of that box.

**One type per photo.** If a frame shows several defects, the most prominent one is chosen. Different photos of one box may have different types when they show different defects.

**Ambiguous cases** (labels taken from test_manifest.csv):

| Photo | Situation | Decision |
|---|---|---|
| damaged/IMG_1519.JPG | the frame shows both a wet stain and a crushed corner | wet_stain as the most prominent defect, box 2 |
| damaged/IMG_1600.JPG | a wet stain across a whole face and a crushed bottom corner | wet_stain, box 16 |
| damaged/IMG_1575.JPG | the frame is strongly blurred | kept as crushed_corner, box 11; blur also occurs in real capture |
| damaged/IMG_1515.JPG | a small defect on a large box | dent, box 1; a hard case for the model |
| intact/IMG_1499.JPG | an undamaged side of box 1, which is damaged in IMG_1515 | intact, box 1 |

No photo was removed for quality: the full set with original EXIF is shown at the defense.

#### Composition by box

- 28 physical boxes. 17 of them have damage, 11 are fully intact.
- All 17 damaged boxes also have photos of an undamaged side. Of the 58 intact photos, 22 come from the 11 fully intact boxes and 36 show undamaged sides of damaged boxes.
- The most photographed boxes are 2 (12 photos), 15 (11) and 17 (9).
- Damaged photos by type: crushed_corner 23, wet_stain 17, dent 16, tear 13.

#### Consequences for evaluation

- **Confidence interval.** As Option B requires, the paired bootstrap resamples the 17 damaged boxes, not the 69 photos. The interval is therefore wider than a per-photo count would give.
- **False alarms.** The test FPR is computed over all 58 intact photos, including undamaged sides of damaged boxes. `fpr_by_box_group.csv` reports it separately for the 11 intact boxes and for the undamaged sides of damaged boxes.
- **Defect types.** Recall by type is computed per photo. One type may be represented by several photos of the same box, so per-type conclusions are tentative.
- **Background.** Most damaged photos were taken on the colourful banner, intact ones more often on the table and floor. The models never see the test set, so this is not leakage, but background may affect errors.
- **Domain shift.** Train/val come from Roboflow web datasets, the test set was shot with a phone at 4032×3024. The threshold is set on val, so the actual test FPR differs from 5%; it is reported next to recall.

## Method

**Task.** Binary classification intact / damaged of a single photo; one logit, loss `BCEWithLogitsLoss`.

**Conditions** (Option B, step 2–3). The 50 real damaged and 100 intact train photos are fixed in every run. Added damaged images: 0 (real_0), 50 SDXL (sdxl_50, synthetic = 50% of the damaged class), 150 SDXL (sdxl_75, 75%), and a classical control with as many images as the better SDXL mix (flip, crop, colour jitter, copy-paste of a real defect patch; `src/controls.py`). Every step samples 8 intact and 8 damaged images with replacement; for a given seed the intact batches are identical in every condition. The number of steps is the same in every run.

**Experiment 2 (main).** ResNet-18 (11.2 M parameters) and EfficientNet-B0 (4.0 M) with torchvision ImageNet weights, ViT-Tiny (5.5 M, timm `vit_tiny_patch16_224.augreg_in21k_ft_in1k`). The whole network is fine-tuned with AdamW, lr 1e-4 for the backbone and 1e-3 for the new head, weight decay 0.01, 300 steps, batch 16, input 224×224 letterboxed without stretching. Seeds 5113, 5114, 5115.

**Threshold.** For each seed, the 6th highest score among the 100 intact val photos; a photo is damaged when its score is strictly above it, so val FPR is exactly 5%.

**Selection rules, locked before the test** in `locked_validation_selection.json` (commit 0625d64, before the test run in commit 52df111):
- best mix per architecture: higher mean val recall of sdxl_50 and sdxl_75, ties go to 50%;
- classical control: same number of added images as the chosen mix;
- main architecture: highest val recall of the real_0 baseline, so the choice does not depend on synthetic data.

**Learning curves.** Every 25 steps each run is evaluated on val in eval mode without gradients. These passes do not change the trained weights; this was checked by training with and without them and comparing the weights bit by bit. Per-step train loss is in `<condition>_<seed>_loss.csv`, curve points in `<condition>_<seed>_curve.csv`, the plot in `learning_curves.png`. The step count was fixed in advance and not chosen from the curves.

## Results

### Validation (used for all choices)

Recall at 5% val FPR, mean ± SD over 3 seeds, in %:

| | 0% | 50% SDXL | 75% SDXL | classical 50 |
|---|---:|---:|---:|---:|
| ResNet-18 | 64.7 ± 9.0 | **79.3 ± 4.6** | 68.0 ± 8.7 | 76.7 ± 8.3 |
| EfficientNet-B0 | 66.0 ± 6.0 | **78.7 ± 10.1** | 78.7 ± 2.3 | 77.3 ± 4.2 |
| ViT-Tiny | 70.7 ± 11.7 | **81.3 ± 6.1** | 62.7 ± 9.5 | 77.3 ± 8.1 |

The 50% mix was chosen for all three architectures (EfficientNet-B0: tie with 75%, resolved to 50% by the rule). ViT-Tiny has the best baseline and became the main architecture.

### Personal test set (evaluated once)

Recall in % (mean ± SD over 3 seeds) / FPR on all 58 intact photos:

| | 0% | 50% SDXL | 75% SDXL | classical 50 |
|---|---:|---:|---:|---:|
| ResNet-18 | 37.7 ± 6.3 / 6.9% | 64.7 ± 15.6 / 16.1% | 44.9 ± 12.9 / 4.0% | 53.1 ± 13.5 / 15.5% |
| EfficientNet-B0 | 12.6 ± 7.3 / 1.7% | 21.3 ± 10.3 / 5.7% | 5.3 ± 3.6 / 0.6% | 12.1 ± 4.7 / 2.9% |
| ViT-Tiny | 44.0 ± 4.7 / 9.8% | 57.5 ± 7.3 / 14.9% | 35.7 ± 9.6 / 8.0% | 52.2 ± 5.2 / 21.3% |

Paired box bootstrap (17 damaged boxes, 10,000 resamples), recall difference in pp:

| | 50% SDXL − 0% | 50% SDXL − classical 50 |
|---|---|---|
| ResNet-18 | +27.1 [+12.0, +41.7] | +11.6 [+1.6, +23.9] |
| EfficientNet-B0 | +8.7 [+1.1, +16.7] | +9.2 [+2.9, +16.4] |
| **ViT-Tiny (main)** | **+13.5 [+5.8, +21.2]** | +5.3 [−3.6, +13.5] |

FPR by box group, from `fpr_by_box_group.csv`, for ViT-Tiny: 3.0% (0%) and 7.6% (50% SDXL) on the 22 photos of fully intact boxes, but 13.9% and 19.4% on the 36 undamaged sides of damaged boxes. 11 of 12 conditions show the same pattern (the exception is EfficientNet-B0 at 0%, 3.0% against 0.9%): the models react to worn boxes even when the visible side has no labeled defect.

### What did not work

- **Experiment 1, small CNN from scratch** (4 conv blocks, 150 steps, 160×160 squashed input): val recall 18.0 ± 12.5% (0%), 21.3 ± 3.1% (50%), 20.0 ± 10.0% (75%), 10.7 ± 2.3% (classical). The spread between seeds was larger than any difference between mixes, so the experiment could not answer the question. It was not evaluated on the test set. Weights, predictions and figures are in `results/01_small_cnn/`.
- **75% synthetic** lowers test recall compared with 50% for every architecture.
- **EfficientNet-B0** reaches 66–79% val recall but only 5–21% on the phone photos: the largest domain-shift loss of the three.
- **Text-only SDXL inpainting** produced weak or wrong defects and was rejected before training.

## Reproducing each result

Hardware: NVIDIA GeForce RTX 3060, CUDA 12.6, Python 3.12.16, torch 2.7.1+cu126, timm 1.0.32 (full list in `config.json`). Experiment 2 took about 15 s (ResNet-18), 29 s (EfficientNet-B0) and 22 s (ViT-Tiny) per run, about 13 minutes for 36 runs.

Commands are run from the repository root.

| Result | Command |
|---|---|
| Test numbers from saved predictions | `python src/analyze_test.py` |
| Inference with any saved model | `python src/predict.py <photo> --arch <arch> --condition <condition> --seed <seed>` |
| Weights present and unchanged | `python src/download_weights.py --verify` |
| Test manifest check | `python src/check_test_manifest.py` |
| Synthetic dataset check | `python src/review_data.py --verify` |
| Experiment 2, retrain on val into a new folder | `python src/arch_experiment.py --commit https://github.com/nurtikaga/parcel-defect-detection/commit/1e46a16953ec2108c585caa23dbe8a248eb8c000 --runs results/rerun` |
| Experiment 2, test on a retrained folder | the same command with `--test test_manifest.csv` |
| Regenerate one synthetic image | `regenerate_one` in `src/review_data.py` (needs `python src/download_model.py` and a CUDA GPU) |
| Figures of experiment 1 | `python src/figures.py --favorites g04_de_009 g01_te_053 g00_we_001 g01_cr_032` |

**Which code produced the results.** Experiment 1 was trained at commit 0e7423b, experiment 2 on val at commit 0625d64 and on the test at commit 52df111. Afterwards the files were moved into `data/`, `src/`, `notebooks/` and `results/`; that commit changed only paths and added a guard against overwriting saved runs. Each run's JSON stores a signature of the code, config, data and initial weights. Because the code file changed, the saved runs no longer match the current signature, and the training functions stop with an error instead of retraining over them. To reproduce training, pass a new folder with `--runs`. Retraining uses the same seeds and deterministic algorithms where PyTorch provides them; some CUDA kernels are nondeterministic, so retrained numbers can differ slightly. The test step refuses to run if `test/` already exists in the target folder.

## Experiment log

`results/02_pretrained_226f0e299637/experiment_log.csv` lists all 36 runs of experiment 2 (all finished with status ok) with architecture, condition, seed, steps, image counts, val recall, final train loss and time. Per-run metrics and the weight SHA-256 are in `<arch>/<condition>_<seed>.json`, per-image val predictions in `<arch>/<condition>_<seed>.csv`, learning curves in `<arch>/<condition>_<seed>_curve.csv` and `_loss.csv`. `results/01_small_cnn/experiment_log.csv` lists the 12 runs of experiment 1, and `results/01_small_cnn/generation_log.csv` the SDXL candidate batches. One draft start of experiment 2 in draft mode (without the commit URL) was interrupted before its first run finished; it produced no results and is not part of the record.
