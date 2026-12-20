"""Create DSSC5113_Option_B_Pretrained.ipynb from the experiment modules."""
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parent
book = nb.v4.new_notebook()
book.metadata.update(
    kernelspec={"display_name": "Python 3 · DSSC5113", "language": "python", "name": "python3"},
    language_info={"name": "python", "version": "3.12", "file_extension": ".py", "mimetype": "text/x-python"},
)


def md(text):
    return nb.v4.new_markdown_cell(text.strip())


def code(text):
    return nb.v4.new_code_cell(text.strip())


book.cells = [
md("""
# DSSC5113 · Option B · Pretrained architectures

**Research question.** At what share of synthetic defects does recall on real damaged parcels improve at the threshold with 5% false alarms on val, and when does it start to drop?

**Hypothesis before the run.** Pretrained networks will raise baseline recall well above the 18% of the small CNN trained from scratch. The 50% SDXL mix will help on tears and wet stains. At 75%, synthetic data will start to crowd out the variety of real defects.

Changes compared with the first experiment:
- ResNet-18, EfficientNet-B0 and ViT-Tiny with ImageNet weights; the whole network is fine-tuned.
- The photo is not stretched to a square; it is fitted into 224×224 with borders (letterbox).
- Data, seeds, the number of intact photos, the threshold rule and batch sampling are unchanged. The number of steps is the same in every condition.
"""),
code("""
from collections import Counter
from IPython.display import Image as NotebookImage, Markdown, display

import pretrained
from arch_experiment import configure, evaluate_test, predict_image, run_all
from classifier import DATA, ROOT, SEEDS, read_csv, real_data
from pretrained import ARCHS, config_record, count_parameters
from review_data import verify_dataset

# URL of the public commit that already contains the filled test_manifest.csv.
PUBLIC_TEST_COMMIT = (
    'https://github.com/nurtikaga/parcel-defect-detection/commit/'
    '1e46a16953ec2108c585caa23dbe8a248eb8c000'
)
if PUBLIC_TEST_COMMIT:
    print('Run folder:', configure(PUBLIC_TEST_COMMIT))
else:
    print('Draft mode: results go to', pretrained.RUNS, '· test evaluation disabled')
config = config_record()
for split, rows in real_data().items():
    print(split, dict(Counter(x.defect or 'intact' for x in rows)))
print(config['gpu'] or config['device'], '· torch', config['torch'], '· timm', config['timm'])
print(pretrained.STEPS, 'steps · batch', config['batch_size'], '· seeds', SEEDS)
for arch in ARCHS:
    print(f'{arch}: {count_parameters(arch):,} parameters')
"""),
code("""
TYPE_NAMES = {'dent': 'Dent', 'tear': 'Tear', 'wet_stain': 'Wet stain', 'crushed_corner': 'Crushed corner'}

def pct(row, key):
    value = row.get(key, '')
    return f"{100 * float(value):.1f}%" if value != '' else '—'

def show(rows, with_arch=True):
    names = (['Architecture'] if with_arch else []) + ['Condition', 'Recall ± SD', 'FPR', *TYPE_NAMES.values()]
    lines = ['| ' + ' | '.join(names) + ' |', '|' + '---|' * len(names)]
    for r in rows:
        sd = f" ± {100 * float(r['recall_sd']):.1f}" if r['recall_sd'] != '' else ''
        cells = [r['arch']] if with_arch else []
        cells += [r['condition'], pct(r, 'recall_mean') + sd, pct(r, 'false_alarm_mean')]
        cells += [pct(r, f'recall_{k}_mean') for k in TYPE_NAMES]
        lines.append('| ' + ' | '.join(cells) + ' |')
    display(Markdown('\\n'.join(lines)))
"""),
md("""
## 1. First experiment · small CNN from scratch

These results are read from results/; the models are not retrained. Recall of about 20% and a spread between seeds of up to 12.5 pp do not allow the mixes to be told apart. This is why the experiment moves to pretrained networks.
"""),
code("""
show(read_csv(ROOT / 'results' / 'validation_summary.csv'), with_arch=False)
"""),
md("""
## 2. Synthetic defects

150 SDXL Inpainting images made from train. The check confirms that every edit lies inside its mask.
"""),
code("""
synthetic = verify_dataset()
print('Types:', dict(Counter(r['defect_type'] for r in synthetic)))
print('Modes:', dict(Counter(r['mode'] for r in synthetic)))
"""),
md("""
## 3. Training · 3 architectures × (0%, 50%, 75%) × 3 seeds + classical control

For each architecture, the best mix is chosen by mean val recall; ties go to 50%. A classical control with the same number of added images is then trained. The architecture for the main comparison is chosen by the val recall of the 0% baseline, so the choice does not depend on synthetic data. All decisions are written to locked_validation_selection.json before the test. Runs that are already trained are loaded from the cache.
"""),
code("""
results, locked = run_all()
for arch, info in locked['archs'].items():
    print(f"{arch}: best mix {info['best_synthetic']}, control {info['classical_control']}")
print('Architecture for the main comparison:', locked['main_arch'])
"""),
code("""
show(read_csv(pretrained.RUNS / 'validation_summary.csv'))
"""),
md("""
### Learning curves

Every 25 steps the model is evaluated on val in eval mode without gradients: val loss and recall at the threshold with 5% false alarms. These passes do not change the weights, so the trained model is the same as without them. The curves are a diagnostic only: the number of steps stays fixed at 300 and is not chosen from them. Line = mean over three seeds, band = min to max. Per-step train loss is saved in *_loss.csv, the curve points in *_curve.csv.
"""),
code("""
display(NotebookImage(filename=str(pretrained.RUNS / 'learning_curves.png')))
"""),
md("""
## 4. Personal test set · single run

Run only after committing the run folder with locked_validation_selection.json. Thresholds come from val. The function saves the predictions of every model, the actual FPR on intact test photos and the paired bootstrap over damaged boxes (10,000 resamples). A second run is blocked.
"""),
code("""
RUN_TEST = False
if RUN_TEST:
    evidence = evaluate_test(ROOT / 'test_manifest.csv', PUBLIC_TEST_COMMIT)
    print(evidence['main_comparison'], evidence['main_result'])
if (pretrained.RUNS / 'test' / 'summary.csv').exists():
    show(read_csv(pretrained.RUNS / 'test' / 'summary.csv'))
else:
    print('The test set has not been evaluated yet.')
"""),
md("""
## 5. Single-image demo

The model of the main architecture with its best mix, and its val threshold. Set the path to any new photo.
"""),
code("""
print(predict_image(DATA / 'train' / 'damaged' / 'tear_001_bc.jpg'))
"""),
]
target = ROOT / "DSSC5113_Option_B_Pretrained.ipynb"
nb.validate(book)
nb.write(book, target)
print(target)
