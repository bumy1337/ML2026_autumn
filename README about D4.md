# Homework 04 — Optimization in Machine Learning

Практическая работа по методам численной оптимизации и их применению к логистической регрессии.

## Что реализовано

- `LineSearchTool`: постоянный шаг, правило Армихо и сильные условия Вольфе.
- `gradient_descent`: градиентный спуск с адаптивным выбором шага и журналом итераций.
- `newton`: метод Ньютона с проверкой положительной определённости матрицы Гессе.
- `LogRegL2Oracle`: функция, градиент и матрица Гессе логистической регрессии с L2-регуляризацией; поддерживаются dense NumPy и sparse SciPy матрицы.
- `grad_finite_diff`, `hess_finite_diff`: численные конечные разности.
- `plot_trajectory_2d.py`: графики линий уровня и траекторий оптимизации.

## Структура проекта

```text
hw04_ML_Optimization/
├── homework-practice-04-Optimization_in_ML.ipynb
├── optimization.py
├── oracles.py
├── plot_trajectory_2d.py
├── test_implementation.py
├── download_data.py
├── requirements.txt
├── README.md
└── data/
```

## Установка и запуск

Рекомендуется Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Откройте и выполните `homework-practice-04-Optimization_in_ML.ipynb` в Jupyter Notebook или JupyterLab.

## Проверка реализации

```bash
python -m pytest -q
```

Тесты проверяют формулы логистической регрессии, численные производные, выбор шага, градиентный спуск, метод Ньютона и формат истории оптимизации.

## Данные LIBSVM (необязательно)

В исходной папке задания преподавателя присутствуют файлы `gisette_scale.bz2`, `gisette_scale.t.bz2`, `real-sim.bz2`, `w8a.txt` и `w8a.t.txt`. Их можно положить в `data/` вручную либо попробовать загрузить автоматически:

```bash
python download_data.py
```

В ноутбуке найдите ячейку с `RUN_LIBSVM = False` и переключите на `True`, чтобы дополнительно запустить эксперименты на имеющихся наборах. Для `real-sim` тестовая часть выделяется из исходного файла с фиксированным `random_state=42`. Метод Ньютона запускается только при числе признаков не более 500, поскольку он использует плотную матрицу Гессе.

Официальная страница LIBSVM с описаниями наборов: <https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html>.

## Результаты

Ноутбук содержит проверку аналитических производных численными конечными разностями, сравнение траекторий оптимизации на квадратичной функции, а также эксперимент с градиентным спуском и методом Ньютона на задаче бинарной классификации. Синтетический набор генерируется с фиксированным `random_state`, поэтому эксперимент воспроизводим.
