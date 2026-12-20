"""Create the notebook from the checked, runnable experiment modules."""
from pathlib import Path

import nbformat as nb

ROOT=Path(__file__).resolve().parent
book=nb.v4.new_notebook()
book.metadata.update(
    kernelspec={"display_name":"Python 3 · DSSC5113","language":"python","name":"python3"},
    language_info={"name":"python","version":"3.12","file_extension":".py","mimetype":"text/x-python"},
)

def md(text):
    return nb.v4.new_markdown_cell(text.strip())


def code(text):
    return nb.v4.new_code_cell(text.strip())


book.cells=[
md("""
# DSSC5113 · Option B
## Repeated experiment with diffusion inpainting

**Research question.** At what share of synthetic defects does recall on real damaged parcels improve at the threshold with 5% false alarms?

**Hypothesis before training.** More natural synthetic data may help at 50%. At 75%, the variety of real defects may give way to repeated generation traits.

All conditions are retrained in this rerun. The architecture, real splits, seeds, number of steps and threshold rule match the previous run. The personal test set was not used.
"""),
code("""
from collections import Counter
from IPython.display import Image as NotebookImage, Markdown, display

from classifier import DATA, RUNS, STEPS, SEEDS, config_record, read_csv, real_data, run_condition
from controls import classical
from experiment import best_synthetic, configure_formal, evaluate_test, predict_image, run_all
from review_data import ACCEPTED, examples, regenerate_selected, verify_dataset
from figures import TYPE_NAMES, CONDITIONS

# For the final run, set the already published commit that contains the personal test set.
PUBLIC_TEST_COMMIT = None
if PUBLIC_TEST_COMMIT:
    RUNS = configure_formal(PUBLIC_TEST_COMMIT)
config = config_record()
for split, rows in real_data().items():
    print(split, dict(Counter(x.defect or 'intact' for x in rows)))
print(config['gpu'] or config['device'], config['torch'], '·', STEPS, 'steps', '·', SEEDS)
"""),
md("""
## 1. Baseline · 0% synthetic

The binary classifier extracts features with four convolutional blocks. Optimizer: AdamW. Loss: BCEWithLogitsLoss. Each step samples eight intact and eight damaged images with replacement. For a given seed, the sequence of intact images is the same in every condition.

The 100 intact and 50 damaged real photos are available in every run. On validation, the threshold for each seed is the sixth highest score among the 100 intact photos. An image is called damaged when its score is strictly above this threshold. Thresholds and per-image predictions are saved.
"""),
code("""
baseline = run_condition('real_0')
"""),
md("""
## 2. Generation · local inpainting

The faces.csv annotation describes the surfaces and corners of intact train boxes. A pilot with text-only inpainting often smoothed the cardboard or left the area without a defect. The final generator therefore takes a visual guide from real damage patches in train. In transfer mode, the patch sets the defect shape on an intact box. In variant mode, SDXL repaints an existing defect; the parent frame and its group are recorded. This keeps the perspective even for complex crushed corners.

The mask limits the edit. For dents, tears and stains it lies on a surface; for a crushed corner it may cover the adjoining edges. SDXL receives an enlarged crop with context. Colour matching at the border and soft blending inside the mask return the result to the original frame. PNG keeps the original pixels outside the mask.

Before the models were compared on val, the candidates were reviewed against four criteria: the subtype is recognisable, the shape fits the box, the texture is preserved, and the edit boundary is not conspicuous. manifest.csv records the source photo, donor, mode, mask, weight revision, prompt and seed.
"""),
code("""
synthetic_manifest = verify_dataset()
print('Model:', synthetic_manifest[0]['model'])
print('Revision:', synthetic_manifest[0]['model_revision'])
print('Accepted synthetic images:', dict(Counter(row['defect_type'] for row in synthetic_manifest)))
print('Modes:', dict(Counter(row['mode'] for row in synthetic_manifest)))
preview = RUNS / 'synthetic_examples.jpg'
if preview.exists():
    display(NotebookImage(filename=str(preview)))
"""),
code("""
# Set 1 to regenerate one image or 150 to regenerate all selected recipes.
REGENERATE_COUNT = 0
if REGENERATE_COUNT:
    regenerate_selected(RUNS / 'regenerated', REGENERATE_COUNT)
"""),
md("""
## 3. Comparing 50% and 75% with the classical control

The 50% mix adds 50 synthetic defects, the 75% mix adds 150. The smaller set is part of the larger one. Each block of 50 synthetic images holds 13 dents, 13 tears, 12 stains and 12 crushed corners.

The control uses as many added images as the better of the two synthetic mixes on val. Ties go to 50%. The control includes flips, crops, colour and brightness changes, and copy-paste of a real defect patch. All transformations use train only.
"""),
code("""
mix_50 = run_condition('sdxl_50', examples(50))
mix_75 = run_condition('sdxl_75', examples(150))
winner = best_synthetic({'sdxl_50':mix_50,'sdxl_75':mix_75})
n_added = {'sdxl_50':50,'sdxl_75':150}[winner]
augmented = run_condition(f'classical_{n_added}', classical(n_added))
results, locked = run_all()
print('Best synthetic mix:', CONDITIONS[winner])
"""),
md("""
## 4. Results on real validation photos

For each condition the table gives the mean and standard deviation of recall over three seeds. The per-subtype breakdown shows which defect drives a change. Val is also used here to choose the mix, so the final conclusion must be checked on the separate personal test set.
"""),
code("""
rows = read_csv(RUNS/'validation_summary.csv')
heading = '| Condition | Recall ± SD | FPR | ' + ' | '.join(TYPE_NAMES.values()) + ' |'
lines = [heading, '|---|---:|---:|---:|---:|---:|---:|']
def percent(row, field):
    return f"{100*float(row[field]):.1f}%"
for row in rows:
    subtypes = ' | '.join(percent(row,f'recall_{kind}_mean') for kind in TYPE_NAMES)
    deviation = f"{100*float(row['recall_sd']):.1f} pp"
    lines.append(f"| {CONDITIONS[row['condition']]} | {percent(row,'recall_mean')} ± {deviation} | {percent(row,'false_alarm_mean')} | {subtypes} |")
display(Markdown('\\n'.join(lines)))
scores_by_name = {row['condition']: row for row in rows}
best_score = float(scores_by_name[winner]['recall_mean'])
base_score = float(scores_by_name['real_0']['recall_mean'])
control_score = float(scores_by_name[locked['classical_control']]['recall_mean'])
print(f'Best mix vs baseline on val: {(best_score-base_score)*100:+.1f} pp')
print(f'Best mix vs classical augmentation on val: {(best_score-control_score)*100:+.1f} pp')
for name in ('validation_recall.png','validation_misses.jpg'):
    if (RUNS/name).exists():
        display(NotebookImage(filename=str(RUNS/name)))
"""),
md("""
On this validation set the best mix, 50%, reached 21.3% recall against 18.0% for the baseline and 10.7% for the classical control. In this mix, recall on tears rose from 7.7% to 15.4% and on wet stains from 5.6% to 16.7%. Recall on dents fell from 35.9% to 28.2%. At 75% the mean recall was 20.0% and the spread between seeds grew. The final conclusion requires the personal test set.
"""),
md("""
## 5. Separate test set and paired bootstrap

First commit the personal photos and their manual labels publicly, before the formal run. Give all photos of one physical box the same box_id. The function applies the frozen val thresholds and saves the predictions and the actual FPR. For the main comparison it resamples the same damaged boxes for the baseline and the best synthetic mix 10,000 times. The interval is built on the mean paired recall difference over three seeds.
"""),
code("""
TEST_ROOT = None
TEST_MANIFEST = None
if all((TEST_ROOT, TEST_MANIFEST, PUBLIC_TEST_COMMIT)):
    print(evaluate_test(TEST_ROOT,TEST_MANIFEST,PUBLIC_TEST_COMMIT))
else:
    print('The personal test set was not evaluated; no final confidence interval yet.')
"""),
md("""
## 6. Checking a single image

predict_image returns the model score, the saved threshold and the binary decision. This cell demonstrates the interface on one available train image.
"""),
code("""
file = DATA/'train'/'damaged'/'tear_001_bc.jpg'
print(predict_image(file, condition=winner))
"""),
]
target=ROOT/"DSSC5113_Option_B_Diffusion.ipynb"
nb.validate(book)
nb.write(book,target)
print(target)
