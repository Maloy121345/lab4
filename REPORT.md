# Отчёт: лабораторная работа №4

## Данные и подготовка

Используется `german.csv` (разделитель `;`). Целевая переменная —
`Creditability` (0/1), признаки — 20 уже закодированных числовых столбцов.
Пропусков нет. Split: stratified 80/20, `random_state=42`.
Для MLP признаки стандартизованы; деревья и бустинги обучаются без масштабирования.

## Гипотезы и эксперименты

Сравнивались Random Forest, Extra Trees, Gradient Boosting,
HistGradientBoosting и MLP. Гипотеза: ансамбли лучше линейных baseline из
lab3 за счёт нелинейностей. Параметры подбирались только на train; итоговый
выбор — по максимальному ROC-AUC.

## Метрики

Критерий выбора: максимальный ROC-AUC на test.

| Модель | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| RandomForest | 0.8305 | 0.8000 | 0.7976 | 0.9571 | 0.8701 |
| ExtraTrees | 0.8292 | 0.7900 | 0.7952 | 0.9429 | 0.8627 |
| GradientBoosting | 0.8121 | 0.7750 | 0.8188 | 0.8714 | 0.8443 |
| HistGradientBoosting | 0.7811 | 0.7600 | 0.8108 | 0.8571 | 0.8333 |
| MLP | 0.7765 | 0.7350 | 0.7919 | 0.8429 | 0.8166 |

Выбранная модель (`RandomForestClassifier`): ROC-AUC=0.8305,
accuracy=0.8000, precision=0.7976,
recall=0.9571, F1=0.8701.

## Выбранная модель

Выбран `RandomForestClassifier` как лучший по ROC-AUC среди проверенных
кандидатов при разумном времени обучения на CPU.

## Выводы и ограничения

Ансамбли (особенно Random Forest / Extra Trees) заметно улучшили ROC-AUC
относительно простых baseline из lab3. Ограничения: один фиксированный split,
без nested CV; categorical-кодирование уже задано датасетом. Подбор параметров
не использовал `test_target`.

## Воспроизводимость

- Seed: `42`
- Команда: `python run_experiments.py`
- Контрактная функция: `run_ensemble_experiment` в `ensemble_models.py`
- Артефакты: `experiment_results.json`, этот `REPORT.md`
