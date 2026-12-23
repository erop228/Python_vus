# Bike Sharing: подготовка датасета к ML

Мини-проект использует почасовой набор **Bike Sharing** из [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). Датасет содержит 17 379 строк и 17 столбцов. Целевая переменная — `cnt`, общее число аренд велосипедов за час; задача — регрессия.

Поля `casual` и `registered` исключены из признаков, так как их сумма образует `cnt` и создаёт утечку цели.

## Запуск

```powershell
python src/report.py data/raw/bike_hour.csv reports
```

Скрипт создаёт `report.xlsx`, `summary.csv`, `cleaned.csv`, подготовленные train/test CSV, `preprocessor.joblib` и `eda.png` в `reports/`.

## Содержимое

- `data/raw/bike_hour.csv` — исходный датасет;
- `src/prep.py` — валидация, очистка, признаки и `ColumnTransformer`;
- `src/report.py` — воспроизводимый CLI-отчёт;
- `notebooks/project.ipynb` — EDA и обоснование решений;
- `tests/test_project.py` — проверки ключевых контрактов.
