# Online Shoppers Purchasing Intention — EDA, модели, метрики, гипотезы

Домашнее задание #1, ML Start 2026.

## Датасет

**Online Shoppers Purchasing Intention** (UCI Machine Learning Repository; Sakar & Kastro, 2018).
12 330 сессий интернет-магазина за год, 17 признаков, целевая переменная `Revenue` — закончилась ли сессия покупкой.
Файл: `data/online_shoppers_intention.csv`
(источник: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset,
он же на Kaggle: https://www.kaggle.com/datasets/imakash3011/online-shoppers-purchasing-intention-dataset).

**Почему этот датасет:**
- дисбаланс классов (15.5 % покупок) — есть смысл выбирать метрики, а не смотреть только на accuracy;
- признаки разных типов: скошенные числовые, категориальные, категории, записанные числами;
- понятный бизнес-смысл (сезонность, новые и вернувшиеся посетители) — из него естественно вытекают гипотезы;
- 12 тыс. строк: CV и подбор гиперпараметров идут быстро.

## Гипотезы (сформулированы до начала работы)

| # | Гипотеза | Критерий |
|---|---|---|
| H1 | `PageValues` — самый важный признак | 1-е место по permutation importance (RF) и по mutual information; логрегрессия только на `PageValues`: CV ROC-AUC ≥ 0.85 |
| H2 | Accuracy почти не отличает модели от константы | прирост accuracy лучшей модели над Dummy ≤ 0.06, accuracy − F1 > 0.2 |
| H3 | Random Forest лучше логистической регрессии | CV ROC-AUC(RF) − CV ROC-AUC(LogReg) ≥ 0.01 |
| H4 | log1p асимметричных признаков улучшит логрегрессию | CV ROC-AUC(log1p + scaler) > CV ROC-AUC(scaler) |
| H5 | Дерево глубже 8 переобучается | при max_depth > 8 train ROC-AUC → 1, CV ROC-AUC падает |
| H6 | Новые посетители покупают чаще вернувшихся | конверсия New > Returning, χ² p < 0.01 |
| H7 | SelectKBest (k = 5, MI) почти не ухудшит RF | падение CV ROC-AUC ≤ 0.01 |

## Протокол

- удалены 125 полных дубликатов (94 % из них — одностраничные «пустые» сессии) → 12 205 строк;
- `train_test_split(test_size=0.2, stratify=y, random_state=42)`; тест используется один раз;
- все сравнения — `StratifiedKFold(5, shuffle=True, random_state=42)` на train, одинаковые фолды;
- вся предобработка внутри `Pipeline` / `ColumnTransformer` (нет утечки): для логрегрессии log1p + StandardScaler + one-hot, для деревьев one-hot;
- модели: DummyClassifier, LogisticRegression, DecisionTree, RandomForest;
- подбор: GridSearchCV (LogReg, Tree), RandomizedSearchCV (RF, 20 из 192 комбинаций), метрика ROC-AUC;
- порог классификации — по out-of-fold вероятностям train (максимум F1);
- отбор признаков: SelectKBest(mutual_info) внутри пайплайна, отбор исходных столбцов по MI внутри CV, permutation importance.

## Результаты

**Тест (2441 сессия), подобранные модели:**

| Модель | ROC-AUC | PR-AUC | F1 (подобранный порог) | precision | recall |
|---|---|---|---|---|---|
| LogReg (C = 0.03, balanced) | 0.926 | 0.679 | 0.675 | 0.621 | 0.738 |
| DecisionTree (depth 6, leaf 50, balanced) | 0.927 | 0.695 | 0.674 | 0.626 | 0.730 |
| **RandomForest** (400 деревьев, depth 6, leaf 30, max_features 0.5) | **0.936** | **0.748** | **0.697** | 0.654 | 0.746 |

**Гипотезы:**

| # | Вердикт | Почему |
|---|---|---|
| H1 | ✅ подтвердилась | permutation importance PageValues 0.309 против 0.047 у Month; MI 0.164 против 0.038; один PageValues даёт CV ROC-AUC 0.862 |
| H2 | ✅ подтвердилась | accuracy моделей на +0.018…+0.029 выше константы (у дерева даже −0.013), при этом F1 0.61–0.66 против 0; accuracy − F1 ≈ 0.21 |
| H3 | ✅ подтвердилась | RF − LogReg = +0.015 CV ROC-AUC, RF лучше в 5 из 5 фолдов; нелинейности (ступенька PageValues > 0) и взаимодействия |
| H4 | ✅ подтвердилась | +0.017 CV ROC-AUC (0.900 → 0.917), разброс по фолдам ниже; log гасит тяжёлые хвосты |
| H5 | ⚠️ частично | переобучение есть, но начинается уже с глубины 5 (максимум CV при глубине 4, 0.915), а не с 8 |
| H6 | ✅ подтвердилась | 24.9 % против 14.1 %, χ² = 129, p ≈ 7·10⁻³⁰ (связь, не причинность) |
| H7 | ❌ не подтвердилась | −0.029 CV ROC-AUC: фильтр по MI после one-hot отбросил Month; top-5 по permutation importance теряет лишь 0.005 |

## Структура репозитория

```
README.md
research.ipynb              — весь код с выводами в markdown-ячейках
research.py                 — тот же код скриптом (ячейки # %%)
requirements.txt
data/online_shoppers_intention.csv
fig_*.png                   — графики, которые сохраняет ноутбук
```

## Как воспроизвести

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute research.ipynb --output research.ipynb
```

Полный прогон — около 10 минут на двух ядрах (дольше всего подбор гиперпараметров случайного леса).
