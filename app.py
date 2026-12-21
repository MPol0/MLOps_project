from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "predictions"


def read_predictions(source):
    """CSV обязательно содержит prediction, actual — необязательный столбец."""
    df = pd.read_csv(source)
    if df.empty or "prediction" not in df.columns:
        raise ValueError("Нужен непустой CSV со столбцом prediction.")
    for column in ["prediction", "actual"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            if not np.isfinite(df[column]).all():
                raise ValueError(f"Столбец {column} должен содержать конечные числа без пропусков.")
    if (df["prediction"] < 0).any():
        raise ValueError("Предсказанная цена не может быть отрицательной.")
    return df


def statistics(df):
    predictions = df["prediction"]
    result = {
        "Количество объектов": len(predictions),
        "Средняя цена": predictions.mean(),
        "Медианная цена": predictions.median(),
        "Стандартное отклонение": predictions.std(ddof=0),
        "90-й перцентиль": predictions.quantile(0.9),
    }
    if "actual" in df.columns:
        errors = predictions - df["actual"]
        result["MAE"] = errors.abs().mean()
        result["RMSE"] = np.sqrt((errors ** 2).mean())
    return result


st.set_page_config(page_title="Airbnb London — предсказания", layout="wide")
st.title("Airbnb London — анализ предсказаний")
st.caption("Сравнение распределений цен, предсказанных моделью RandomForestRegressor")

col1, col2 = st.columns(2)
reference_file = col1.file_uploader("Базовая выборка (CSV)", type="csv", key="reference")
current_file = col2.file_uploader("Новая выборка (CSV)", type="csv", key="current")

try:
    reference = read_predictions(reference_file if reference_file is not None else DATA_DIR / "validation_predictions.csv")
    current = read_predictions(current_file if current_file is not None else DATA_DIR / "test_predictions.csv")
except (ValueError, OSError) as error:
    st.error(f"Не удалось прочитать данные: {error}")
    st.stop()

col1.caption(reference_file.name if reference_file is not None else "Июнь 2026 · validation")
col2.caption(current_file.name if current_file is not None else "Сентябрь 2026 · test")

ref = reference["prediction"]
new = current["prediction"]

st.subheader("Новая выборка")
c1, c2, c3 = st.columns(3)
c1.metric("Количество объектов", len(new), delta=int(len(new) - len(ref)), delta_color="off")
c2.metric("Средняя предсказанная цена", f"{new.mean():.2f}", delta=f"{new.mean() - ref.mean():+.2f}", delta_color="off")
c3.metric("Медианная предсказанная цена", f"{new.median():.2f}", delta=f"{new.median() - ref.median():+.2f}", delta_color="off")
st.caption("Изменения рассчитаны относительно базовой выборки.")

st.subheader("Сравнение статистик")
summary = pd.DataFrame({"Базовая": statistics(reference), "Новая": statistics(current)})
st.dataframe(summary.round(2))
if "actual" not in reference.columns or "actual" not in current.columns:
    st.caption("MAE и RMSE рассчитываются только для выборок, в которых есть столбец actual.")

# Общие интервалы для обеих выборок и доли вместо абсолютных частот.
st.subheader("Распределение предсказанных цен")
bins = [0, 50, 100, 150, 200, 300, 500, 1000, 2000, np.inf]
labels = ["0–50", "50–100", "100–150", "150–200", "200–300", "300–500", "500–1000", "1000–2000", "2000+"]
histogram = pd.DataFrame({
    "Базовая": pd.cut(ref, bins=bins, labels=labels, right=False).value_counts(normalize=True, sort=False) * 100,
    "Новая": pd.cut(new, bins=bins, labels=labels, right=False).value_counts(normalize=True, sort=False) * 100,
}).rename_axis("Диапазон цены").reset_index()
histogram = histogram.melt(id_vars="Диапазон цены", var_name="Выборка", value_name="Доля, %")
chart = alt.Chart(histogram).mark_bar().encode(
    x=alt.X("Диапазон цены:N", sort=labels, axis=alt.Axis(labelAngle=0)),
    xOffset="Выборка:N",
    y=alt.Y("Доля, %:Q"),
    color=alt.Color("Выборка:N", scale=alt.Scale(domain=["Базовая", "Новая"], range=["#64748b", "#0d9488"])),
    tooltip=["Диапазон цены", "Выборка", alt.Tooltip("Доля, %:Q", format=".2f")],
).properties(height=320)
st.altair_chart(chart)
st.caption("Одинаковые ценовые диапазоны и относительные частоты позволяют сравнивать выборки разного объёма.")

# Второй график: сравнение квантилей, включая верхний хвост распределения.
st.subheader("Сравнение перцентилей")
percentiles = np.array([10, 25, 50, 75, 90, 95, 99])
quantiles = pd.DataFrame({
    "Базовая": ref.quantile(percentiles / 100).to_numpy(),
    "Новая": new.quantile(percentiles / 100).to_numpy(),
}, index=percentiles).rename_axis("Перцентиль")
st.line_chart(quantiles, color=["#64748b", "#0d9488"])
st.caption("Например, 90-й перцентиль — цена, ниже или на уровне которой находятся примерно 90% прогнозов.")

with st.expander("Первые 20 строк новой выборки"):
    st.dataframe(current.head(20))
