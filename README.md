# Python Data Processing

Учебный репозиторий по обработке данных на Python: лабораторные работы, примеры данных и мини-проект подготовки датасета к ML.

## Структура

```text
Python_vus/
├── labs/                         # лабораторные работы 1–7
│   ├── lab01/ ... lab07/
│   └── lab04/                    # ноутбук и файлы S&P 500/продаж
├── data/
│   └── examples/                 # небольшие файлы и изображения из лабораторных
├── docs/
│   └── project_assignment.docx  # требования к мини-проекту
└── project/                      # самостоятельный ML-проект Bike Sharing
    ├── data/raw/                 # исходный датасет UCI
    ├── notebooks/project.ipynb   # исследование и EDA
    ├── src/prep.py               # очистка и препроцессор
    ├── src/report.py             # CLI-генератор отчёта
    ├── reports/                  # созданные результаты
    └── tests/                    # проверки проекта
```

## Лабораторные работы

Все лабораторные ноутбуки находятся в отдельных папках `labs/lab01`–`labs/lab07`. В `data/examples` лежат общие небольшие файлы и изображения, использовавшиеся в учебных примерах.

## Мини-проект Bike Sharing

Проект использует почасовой набор [Bike Sharing из UCI](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset): 17 379 строк и 17 столбцов. Цель — регрессия для `cnt` (число аренд за час). Поля `casual` и `registered` исключены из признаков, потому что их сумма равна цели.

Запуск из каталога `project`:

```powershell
cd project
python src/report.py data/raw/bike_hour.csv reports
```

Будут созданы Excel-отчёт, CSV-сводка, очищенный датасет, train/test, `preprocessor.joblib` и PNG-график. Разбиение фиксировано (`random_state=42`), а препроцессор обучается только на train.

Зависимости: `pandas`, `openpyxl`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`.
