from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title='Прогнозы Airbnb', layout='wide')
st.title('Цена за ночь в Airbnb')

data_dir = Path(__file__).resolve().parents[1] / 'mlflow'
with st.sidebar:
    source = st.radio('Данные', ['Пример Airbnb', 'Загрузить CSV'])
    if source == 'Пример Airbnb':
        baseline = data_dir / 'baseline.csv'
        current = data_dir / 'current.csv'
    else:
        baseline = st.file_uploader('Базовая выборка', type='csv')
        current = st.file_uploader('Новая выборка', type='csv')

samples = {}
for name, file in [('Базовая', baseline), ('Новая', current)]:
    if file is None:
        continue

    try:
        df = pd.read_csv(file)
        values = pd.to_numeric(df['prediction'])
    except (OSError, KeyError, ValueError):
        st.error(f'{name} выборка: нужен CSV с числовым столбцом prediction.')
        st.stop()

    if values.empty or not np.isfinite(values).all():
        st.error(f'{name} выборка: проверьте, что prediction заполнен числами без пропусков.')
        st.stop()

    if source == 'Пример Airbnb':
        name = f"{name} · {df['snapshot_date'].iloc[0]}"
    samples[name] = values

if not samples:
    st.info('Загрузите один или два CSV со столбцом prediction.')
    st.stop()

edges = np.histogram_bin_edges(pd.concat(samples.values()), bins=25)
distribution = pd.DataFrame({'start': edges[:-1], 'end': edges[1:]})
quantiles = pd.DataFrame(index=[10, 25, 50, 75, 90, 95])
rows = []

for name, values in samples.items():
    counts, _ = np.histogram(values, bins=edges)
    distribution[name] = counts / len(values)
    quantiles[name] = values.quantile(quantiles.index / 100).to_numpy()

    rows.append({
        'Выборка': name,
        'Объектов': len(values),
        'Среднее': values.mean(),
        'Медиана': values.median(),
        '90-й процентиль': values.quantile(0.9)
    })

summary = pd.DataFrame(rows)
st.dataframe(summary.round(2), hide_index=True)

colors = ['#176D70', '#D26036'][:len(samples)]
distribution = distribution.melt(id_vars=['start', 'end'], var_name='Выборка', value_name='Доля')
histogram = alt.Chart(distribution).mark_bar(opacity=0.6).encode(
    x=alt.X('start:Q', bin='binned', title='Цена за ночь'),
    x2='end:Q',
    y=alt.Y('Доля:Q', stack=None, axis=alt.Axis(format='.0%')),
    color=alt.Color('Выборка:N', scale=alt.Scale(range=colors), legend=alt.Legend(orient='top', title=None)),
    tooltip=['Выборка', alt.Tooltip('Доля:Q', format='.1%')]
)

left, right = st.columns(2)
left.subheader('Распределение прогнозов')
left.altair_chart(histogram, width='stretch')
right.subheader('Процентили')
right.line_chart(quantiles, x_label='Процентиль', y_label='Цена за ночь', color=colors)
