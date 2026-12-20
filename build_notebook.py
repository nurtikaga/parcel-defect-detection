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
# DSSC5113 · Вариант B
## Повтор эксперимента с диффузионным inpainting

**Вопрос исследования.** При какой доле синтетических дефектов полнота на реальных повреждённых посылках растёт при пороге с 5% ложных тревог?

**Гипотеза до обучения.** Более естественная синтетика может помочь при 50%. При 75% разнообразие реальных дефектов может уступить место повторяющимся чертам генерации.

В этом повторе заново обучены все варианты. Архитектура, реальные сплиты, seed, число шагов и правило порога совпадают с предыдущим прогоном. Личный тест не использовался.
"""),
code("""
from collections import Counter
from IPython.display import Image as NotebookImage, Markdown, display

from classifier import DATA, RUNS, STEPS, SEEDS, config_record, read_csv, real_data, run_condition
from controls import classical
from experiment import best_synthetic, configure_formal, evaluate_test, predict_image, run_all
from review_data import ACCEPTED, examples, regenerate_selected, verify_dataset
from figures import RU, CONDITIONS

# Для финального прогона укажите уже опубликованный коммит с личным test.
PUBLIC_TEST_COMMIT = None
if PUBLIC_TEST_COMMIT:
    RUNS = configure_formal(PUBLIC_TEST_COMMIT)
config = config_record()
for split, rows in real_data().items():
    print(split, dict(Counter(x.defect or 'intact' for x in rows)))
print(config['gpu'] or config['device'], config['torch'], '·', STEPS, 'шагов', '·', SEEDS)
"""),
md("""
## 1. Baseline · 0% синтетики

Бинарный классификатор извлекает признаки четырьмя свёрточными блоками. Оптимизатор AdamW. Потери BCEWithLogitsLoss. На каждом шаге выбираются восемь целых и восемь повреждённых изображений с возвращением. Для данного seed последовательность целых изображений совпадает во всех условиях.

100 целых и 50 повреждённых реальных фото доступны во всех прогонах. На валидации для каждого seed выбирается шестой по величине score среди 100 целых фото. Изображение считается повреждённым при score строго выше этого порога. Пороги и индивидуальные предсказания сохраняются.
"""),
code("""
baseline = run_condition('real_0')
"""),
md("""
## 2. Генерация · локальный inpainting

Разметка faces.csv описывает поверхности и углы целых коробок из train. Пробный inpainting по одному тексту часто сглаживал картон или оставлял область без дефекта. Поэтому итоговый генератор получает визуальную основу из реальных участков повреждений train. В режиме transfer фрагмент задаёт форму дефекта на целой коробке. В режиме variant SDXL перерисовывает существующий дефект; родительский кадр и его группа остаются записаны. Так можно сохранять перспективу даже у сложных смятых углов.

Маска ограничивает редактирование. Для вмятин, разрывов и пятен она ложится на поверхность, а у смятого угла может захватывать прилегающие края. SDXL получает увеличенный фрагмент с контекстом. Согласование цвета по краю и мягкое смешивание внутри маски возвращают результат в исходный кадр. PNG сохраняет исходные пиксели за пределами маски.

До сравнения моделей на val кандидаты просмотрены по четырём критериям. Можно различить нужный подтип, форма соответствует коробке, сохраняется фактура, граница правки не бросается в глаза. В manifest.csv записаны исходное фото, донор, режим, маска, ревизия весов, запрос и seed.
"""),
code("""
synthetic_manifest = verify_dataset()
print('Модель:', synthetic_manifest[0]['model'])
print('Версия:', synthetic_manifest[0]['model_revision'])
print('Принятые синтетические фото:', dict(Counter(row['defect_type'] for row in synthetic_manifest)))
print('Режимы:', dict(Counter(row['mode'] for row in synthetic_manifest)))
preview = RUNS / 'synthetic_examples.jpg'
if preview.exists():
    display(NotebookImage(filename=str(preview)))
"""),
code("""
# Укажите 1 для одного кадра или 150 для повторной генерации всех выбранных рецептов.
REGENERATE_COUNT = 0
if REGENERATE_COUNT:
    regenerate_selected(RUNS / 'regenerated', REGENERATE_COUNT)
"""),
md("""
## 3. Сравнение 50% и 75% с классическим контролем

При 50% добавлены 50 синтетических повреждений, при 75% добавлены 150. Меньший набор входит в больший. В каждом блоке из 50 синтетических кадров 13 вмятин, 13 разрывов, 12 пятен и 12 смятых углов.

Контроль использует тот же объём дополнительных примеров, что и лучшая из двух синтетических смесей на val. При равенстве выбирается 50%. Контроль включает отражение, кадрирование, изменение цвета и яркости, а также перенос реального участка с дефектом. Все преобразования выполняются только на train.
"""),
code("""
mix_50 = run_condition('sdxl_50', examples(50))
mix_75 = run_condition('sdxl_75', examples(150))
winner = best_synthetic({'sdxl_50':mix_50,'sdxl_75':mix_75})
n_added = {'sdxl_50':50,'sdxl_75':150}[winner]
augmented = run_condition(f'classical_{n_added}', classical(n_added))
results, locked = run_all()
print('Лучшая синтетическая смесь:', CONDITIONS[winner])
"""),
md("""
## 4. Что видно на реальной валидации

Для каждого условия приводятся среднее и стандартное отклонение recall по трём seed. Разбивка по подтипам позволяет увидеть, какой дефект обеспечил изменение. Здесь val используется также для выбора смеси. Итоговый вывод исследования следует проверить на отдельном личном тесте.
"""),
code("""
rows = read_csv(RUNS/'validation_summary.csv')
heading = '| Условие | Recall ± SD | FPR | ' + ' | '.join(RU.values()) + ' |'
lines = [heading, '|---|---:|---:|---:|---:|---:|---:|']
def percent(row, field):
    return f"{100*float(row[field]):.1f}%"
for row in rows:
    subtypes = ' | '.join(percent(row,f'recall_{kind}_mean') for kind in RU)
    deviation = f"{100*float(row['recall_sd']):.1f} п.п."
    lines.append(f"| {CONDITIONS[row['condition']]} | {percent(row,'recall_mean')} ± {deviation} | {percent(row,'false_alarm_mean')} | {subtypes} |")
display(Markdown('\\n'.join(lines)))
scores_by_name = {row['condition']: row for row in rows}
best_score = float(scores_by_name[winner]['recall_mean'])
base_score = float(scores_by_name['real_0']['recall_mean'])
control_score = float(scores_by_name[locked['classical_control']]['recall_mean'])
print(f'Лучшая смесь против baseline на val: {(best_score-base_score)*100:+.1f} п.п.')
print(f'Лучшая смесь против классических аугментаций на val: {(best_score-control_score)*100:+.1f} п.п.')
for name in ('validation_recall.png','validation_misses.jpg'):
    if (RUNS/name).exists():
        display(NotebookImage(filename=str(RUNS/name)))
"""),
md("""
На этой валидации лучшая смесь 50% набрала 21,3% recall против 18,0% у baseline и 10,7% у классического контроля. В этой смеси recall на разрывах вырос с 7,7% до 15,4%, на мокрых пятнах с 5,6% до 16,7%. Для вмятин показатель снизился с 35,9% до 28,2%. При 75% средняя полнота составила 20,0% и разброс между seed вырос. Проверка на личном тесте нужна для итогового вывода.
"""),
md("""
## 5. Отдельный test и парный bootstrap

Сначала зафиксируйте личные фото и их ручную разметку в публичном коммите до формального прогона. Разным снимкам одной физической коробки задайте одинаковый box_id. Готовая функция применяет замороженные пороги с val и сохраняет предсказания и фактический FPR. Для основного сравнения она ресэмплирует одни и те же повреждённые коробки для baseline и лучшей синтетической смеси 10 000 раз. Интервал строится по средней парной разнице recall трёх seed.
"""),
code("""
TEST_ROOT = None
TEST_MANIFEST = None
if all((TEST_ROOT, TEST_MANIFEST, PUBLIC_TEST_COMMIT)):
    print(evaluate_test(TEST_ROOT,TEST_MANIFEST,PUBLIC_TEST_COMMIT))
else:
    print('Личный тест не оценивался, итогового доверительного интервала пока нет.')
"""),
md("""
## 6. Проверка одного изображения

Функция predict_image возвращает оценку модели, сохранённый порог и бинарное решение. Эта ячейка демонстрирует интерфейс на одном доступном кадре из train.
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

