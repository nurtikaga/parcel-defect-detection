# Option B · Repeated experiment with diffusion inpainting

This rerun tests how local synthetic defects affect recall at the threshold that gives 5% false alarms on val. The previous version used a VAE and produced visible blending artifacts.

**Hypothesis before the run.** More natural changes to cardboard texture and box shape may raise recall at 50%. At 75%, synthetic images may crowd out the variety of real damage. Visual quality and classification results are assessed separately.

The rerun fixes the original train and val sets, the architecture, three seeds, 150 steps per run and the threshold rule. It is a local validation experiment; the personal test set was not used. The test set is described in the section "Personal test set".

## Personal test set

### Collection

- 127 box photos in data/test: 69 damaged and 58 intact. The author took all photos with an iPhone 16 Pro on 20.12.2026 between 13:14 and 18:08.
- EXIF is kept: phone model and capture time. The files contain no GPS coordinates.
- The photos contain no names, addresses, phone numbers or order numbers. Stickers carry product information only.
- Photos were taken in several places: a metal table, a table with a colourful banner, a carpet and a wooden floor. Light and angle vary.
- No test photo appears in train/val, and the test set contains no synthetic images. The absence of exact duplicates with train/val is checked by SHA-256 during evaluation.
- The photos entered the repository in commit 0e7423b. The manual labels in test_manifest.csv were added in a separate commit before the pretrained models were trained. The set does not change after that commit.

### Labels in test_manifest.csv

| Column | Rule |
|---|---|
| file | path relative to data/test |
| label | intact or damaged; matches the folder |
| defect_type | for damaged one of dent, tear, wet_stain, crushed_corner; empty for intact |
| box_id | physical box number; all photos of one box share it |

The defect types follow the train/val definitions in data/SOURCE_ATTRIBUTION.md: an indentation, a break in the material, a moisture stain, a deformation of a corner or the adjoining edge.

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

### Composition by box

- 28 physical boxes. 17 of them have damage, 11 are fully intact.
- All 17 damaged boxes also have photos of an undamaged side. Of the 58 intact photos, 22 come from the 11 fully intact boxes and 36 show undamaged sides of damaged boxes.
- The most photographed boxes are 2 (12 photos), 15 (11) and 17 (9).
- Damaged photos by type: crushed_corner 23, wet_stain 17, dent 16, tear 13.

### Consequences for evaluation

- **Confidence interval.** As Option B requires, the paired bootstrap resamples the 17 damaged boxes, not the 69 photos. The interval is therefore wider than a per-photo count would give. It is an honest estimate of uncertainty with 17 independent objects.
- **False alarms.** The test FPR is computed over all 58 intact photos, including undamaged sides of damaged boxes. The error analysis reports FPR separately for the 11 intact boxes and for the undamaged sides of damaged boxes, because the model may react to general wear of a box.
- **Defect types.** Recall by type is computed per photo. One type may be represented by several photos of the same box, so per-type conclusions are tentative.
- **Background.** Most damaged photos were taken on the colourful banner, intact ones more often on the table and floor. The model is trained only on train/val and never sees the test set, so this is not leakage. Background may still affect errors, and it is one of the causes used to group them.
- **Domain shift.** Train/val come from Roboflow web datasets, the test set was shot with a phone at 4032×3024. The threshold is set on val, so the actual test FPR may differ from 5%; it is reported next to recall.

## Changes in generation

- For 71 intact boxes, surfaces were annotated where a defect can be placed with correct perspective.
- The generator is [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) with the fixed weight revision 115134f363124c53c7d878647567d04daf26e41e.
- A real defect patch from train sets the shape. The model changes texture and edges locally. Variants of complex damage are also created by repainting an already damaged area. Both sources are recorded per image.
- A pilot batch with text prompts only was rejected. In most frames the defect shape was weak or replaced by a colour change.
- Selection considered subtype readability, geometry, texture continuity and a natural surrounding. Val and test data were not used for selection.
- A check compares every pixel outside the binary mask with the source. Accepted images and masks are saved as PNG.

## Running

Open DSSC5113_Option_B_Diffusion.ipynb or run experiment.py from a prepared Python environment. A local install uses the versions in requirements.txt and the PyTorch CUDA 12.6 build. Classifier weights, the training log, per-image val predictions and the summary are in results/.

The final synthetic set is in generated/sdxl. To regenerate a single image, use regenerate_one from review_data.py. It needs the saved recipe and mask, a CUDA GPU and the downloaded SDXL revision; download_model.py puts it in the local cache. For a new batch of candidates, guided.py creates one with fixed parameters. The visual selection decisions are stored in review.

For the final run, set the published commit of the personal test set in the first cell. Models are then trained in a separate folder. The file test_manifest_template.csv defines the format of the manual labels. The notebook computes the final recall and the paired confidence interval.

## Experiment with pretrained architectures

The small CNN trained from scratch reached about 20% recall on val, and the spread between seeds was larger than the difference between mixes. The same plan is therefore repeated with ResNet-18, EfficientNet-B0 (ImageNet weights from torchvision) and ViT-Tiny (timm vit_tiny_patch16_224.augreg_in21k_ft_in1k). The whole network is fine-tuned: AdamW, lr 1e-4 for the network and 1e-3 for the new head, 300 steps, a batch of 8 intact + 8 damaged, a 224×224 input letterboxed without stretching. The code is in pretrained.py and arch_experiment.py; the notebook is DSSC5113_Option_B_Pretrained.ipynb.

Every 25 steps each run is evaluated on val in eval mode without gradients (val loss and recall at 5% FPR). These passes do not change the trained weights; this was checked by training with and without them and comparing the weights bit by bit. Per-step train loss is saved in `<condition>_<seed>_loss.csv`, curve points in `<condition>_<seed>_curve.csv`, and the plot in learning_curves.png. The curves are a diagnostic: the step count is fixed in advance and is not chosen from the test set.

The selection rules are locked before the test in locked_validation_selection.json:
- The best mix for each architecture is chosen by mean val recall. Ties go to 50%.
- The classical control gets as many added images as the best mix.
- The architecture for the main comparison is chosen by the val recall of the 0% baseline.

Run order:
1. Fill in test_manifest.csv and check it: `python check_test_manifest.py` (on Windows: `py check_test_manifest.py`).
2. Commit and push the manifest and the code.
3. Training on val: `python arch_experiment.py --commit <commit URL>` or sections 1–3 of the notebook.
4. Commit the runs_pretrained/<hash> folder without weights. Publish the weights as a separate archive; their SHA-256 is stored in each run's JSON.
5. A single test run: `python arch_experiment.py --commit <commit URL> --test test_manifest.csv`.

## Result of the local rerun

Out of 390 candidates, 150 PNGs with four damage types were selected. They use 65 source frames from train. In 41 examples a defect was transferred to an intact box with local SDXL repainting. In 109 examples SDXL modified an existing defect. Masks and recipes are saved. One accepted example was reproduced from its recipe with an exact pixel match.

| Condition | Val recall | SD across runs, pp | False alarms |
|---|---:|---:|---:|
| 0% synthetic | 18.0% | 12.5 | 5.0% |
| 50% SDXL | 21.3% | 3.1 | 5.0% |
| 75% SDXL | 20.0% | 10.0 | 5.0% |
| Classical augmentation, 50 images | 10.7% | 2.3 | 5.0% |

On this validation set the 50% mix improved detection of tears and wet stains but lowered recall on dents. The personal test result and the confidence interval for the final comparison are not available yet.
