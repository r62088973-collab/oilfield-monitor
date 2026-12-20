import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

st.set_page_config(page_title="Цифровой двойник нефтепромысла", page_icon="🛢️", layout="wide")

@st.cache_resource
def train_models():
    np.random.seed(42)
    n_samples = 1000
    df = pd.DataFrame({
        'p_zab': np.random.uniform(50, 250, n_samples),
        'p_ust': np.random.uniform(10, 60, n_samples),
        'water_cut': np.random.uniform(5, 95, n_samples),
        'gas_factor': np.random.uniform(30, 300, n_samples),
        'perm': np.random.uniform(10, 500, n_samples),
        'temp': np.random.uniform(40, 110, n_samples),
    })
    y_well = (0.15 * df['perm'] + 0.3 * (df['p_zab'] - df['p_ust']) - 0.8 * df['water_cut'] + 0.05 * df['gas_factor'] + np.random.normal(0, 8, n_samples)).clip(lower=2.0)
    model_well = RandomForestRegressor(n_estimators=100, random_state=42).fit(df, y_well)

    np.random.seed(101)
    n_pump = 1200
    df_pump = pd.DataFrame({
        't_mot': np.random.uniform(60, 145, n_pump),
        'vib': np.random.uniform(0.5, 9.5, n_pump),
        'curr': np.random.uniform(30, 85, n_pump),
        'p_in': np.random.uniform(15, 90, n_pump),
    })
    risk = ((df_pump['t_mot'] > 115).astype(int) * 2 + (df_pump['vib'] > 5.5).astype(int) * 2 + (df_pump['curr'] > 70).astype(int) + (df_pump['p_in'] < 25).astype(int))
    y_pump = ((risk >= 2) ^ (np.random.choice((0, 1), size=n_pump, p=(0.92, 0.08)) == 1)).astype(int)
    model_pump = RandomForestClassifier(n_estimators=100, random_state=42).fit(df_pump, y_pump)

    np.random.seed(202)
    n_pipe = 1200
    p_in = np.random.uniform(35, 65, n_pipe)
    p_out = p_in - np.random.uniform(2, 10, n_pipe)
    q_in = np.random.uniform(120, 300, n_pipe)
    q_out = q_in - np.random.uniform(0, 2.5, n_pipe)
    temp_oil = np.random.uniform(22, 55, n_pipe)
    scen = np.random.choice((0, 1, 2), size=n_pipe, p=(0.60, 0.20, 0.20))
    p_out = np.where(scen == 1, p_out - np.random.uniform(10, 20, n_pipe), p_out)
    q_out = np.where(scen == 1, q_out - np.random.uniform(15, 45, n_pipe), q_out)
    p_in = np.where(scen == 2, p_in + np.random.uniform(15, 28, n_pipe), p_in)
    temp_oil = np.where(scen == 2, np.random.uniform(6, 17, n_pipe), temp_oil)
    X_pipe = pd.DataFrame(np.column_stack((p_in, p_out, q_in, q_out, temp_oil, p_in - p_out, q_in - q_out)), columns=('p_in', 'p_out', 'q_in', 'q_out', 't', 'dp', 'dq'))
    model_pipe = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_pipe, scen)

    np.random.seed(303)
    n_qual = 1000
    df_qual = pd.DataFrame({'dens': np.random.uniform(800, 930, n_qual), 'sulf': np.random.uniform(0.1, 3.5, n_qual), 'salt': np.random.uniform(10, 500, n_qual)})
    y_qual = (48.0 - 0.06 * (df_qual['dens'] - 800) - 2.5 * df_qual['sulf'] - 0.005 * df_qual['salt'] + np.random.normal(0, 0.5, n_qual)).clip(lower=18.0)
    model_qual = RandomForestRegressor(n_estimators=100, random_state=42).fit(df_qual, y_qual)

    return model_well, model_pump, model_pipe, model_qual

model_well, model_pump, model_pipe, model_qual = train_models()

def show_card(title, main_text, sub_text, advice, color, bg):
    st.markdown(
        f"<div style='padding:20px; border-left:6px solid {color}; background:{bg}; border-radius:8px;'>"
        f"<div style='color:#555; font-size:13px; font-weight:bold;'>{title}</div>"
        f"<div style='color:{color}; font-size:24px; font-weight:bold; margin:6px 0;'>{main_text}</div>"
        f"<div style='color:#111; font-size:15px;'>{sub_text}</div>"
        f"<div style='color:#333; font-size:14px; margin-top:8px;'>{advice}</div></div>",
        unsafe_allow_html=True
    )

st.title("🛢️ Цифровой двойник нефтепромысла")
st.subheader("Интеллектуальная система мониторинга добычи, оборудования и экономики")

tab1, tab2, tab3, tab4 = st.tabs(["1. Дебит скважины", "2. Диагностика УЭЦН", "3. Трубопровод", "4. Экономика"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        w1 = st.slider("Забойное давление (атм)", 50, 250, 180, 5)
        w2 = st.slider("Устьевое давление (атм)", 10, 60, 25, 1)
        w3 = st.slider("Обводненность (%)", 5, 95, 30, 1)
        w4 = st.slider("Газовый фактор (м³/т)", 30, 300, 120, 10)
        w5 = st.slider("Проницаемость пласта (мД)", 10, 500, 250, 10)
        w6 = st.slider("Температура пласта (°C)", 40, 110, 75, 5)
    with c2:
        res = float(model_well.predict([[w1, w2, w3, w4, w5, w6]])[0])
        c = "#2e7d32" if res > 80 else ("#ef6c00" if res > 40 else "#c62828")
        show_card("ПРОГНОЗ ДЕБИТА НЕФТИ", f"{res:.2f} т/сут", "Расчет модели Random Forest", "", c, "#f8f9fa")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        p1 = st.slider("Температура двигателя (°C)", 60, 145, 85, 1)
        p2 = st.slider("Вибрация насоса (мм/с)", 0.5, 9.5, 2.1, 0.2)
        p3 = st.slider("Ток двигателя (А)", 30, 85, 48, 1)
        p4 = st.slider("Давление на приеме (атм)", 15, 90, 55, 1)
    with c2:
        prob = float(model_pump.predict_proba([[p1, p2, p3, p4]])[0][1]) * 100
        if prob < 35:
            st_txt, c, bg, adv = "ШТАТНАЯ РАБОТА (НОРМА)", "#2e7d32", "#e8f5e9", "Параметры в норме. Вмешательство не требуется."
        elif prob < 70:
            st_txt, c, bg, adv = "ПРЕДУПРЕЖДЕНИЕ (ИЗНОС)", "#ef6c00", "#fff3e0", "Снизьте частоту вращения насоса и усильте контроль."
        else:
            st_txt, c, bg, adv = "КРИТИЧЕСКИЙ РИСК ОТКАЗА!", "#c62828", "#ffebee", "Высокий риск перегрева/заклинивания! Требуется остановка."
        show_card("ДИАГНОСТИКА УЭЦН", st_txt, f"Вероятность отказа (48 ч): <b>{prob:.1f}%</b>", f"<b>Рекомендация:</b> {adv}", c, bg)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        t1 = st.slider("Давление на входе (атм)", 20, 95, 48, 1)
        t2 = st.slider("Давление на выходе (атм)", 5, 65, 42, 1)
        t3 = st.slider("Расход на входе (м³/ч)", 100, 300, 200, 5)
        t4 = st.slider("Расход на выходе (м³/ч)", 50, 300, 199, 5)
        t5 = st.slider("Температура нефти (°C)", 5, 55, 35, 1)
    with c2:
        dp, dq = t1 - t2, t3 - t4
        cls = int(model_pipe.predict([[t1, t2, t3, t4, t5, dp, dq]])[0])
        conf = float(model_pipe.predict_proba([[t1, t2, t3, t4, t5, dp, dq]])[0][cls]) * 100
        if cls == 0:
            st_txt, c, bg, adv = "ШТАТНАЯ ПЕРЕКАЧКА (НОРМА)", "#2e7d32", "#e8f5e9", "Герметичность подтверждена. Баланс в норме."
        elif cls == 1:
            st_txt, c, bg, adv = "ТРЕВОГА: УТЕЧКА!", "#c62828", "#ffebee", f"Потеря объема {dq:.1f} м³/ч! Срочно перекрыть задвижки."
        else:
            st_txt, c, bg, adv = "ПРЕДУПРЕЖДЕНИЕ: ПАРАФИНОВЫЙ ЗАСОР", "#ef6c00", "#fff3e0", f"Перепад {dp:.1f} атм при низкой температуре. Запустить скребок."
        show_card("КОНТРОЛЬ ТРУБОПРОВОДА", st_txt, f"Перепад: <b>{dp:.1f} атм</b> | Потеря: <b>{dq:.1f} м³/ч</b> | Уверенность ИИ: <b>{conf:.1f}%</b>", f"<b>Действие:</b> {adv}", c, bg)

with tab4:
    c1, c2 = st.columns(2)
    with c1:
        e1 = st.slider("Плотность нефти (кг/м³)", 800, 930, 845, 2)
        e2 = st.slider("Содержание серы (%)", 0.1, 3.5, 0.8, 0.1)
        e3 = st.slider("Соли и примеси (мг/л)", 10, 500, 80, 10)
        e4 = st.slider("Суточный дебит (т/сут)", 5, 200, 65, 5)
    with c2:
        price = float(model_qual.predict([[e1, e2, e3]])[0])
        rev = price * e4
        if e1 < 850 and e2 < 0.6:
            gr_name, c, bg, adv = "ОСОБО ЛЕГКАЯ / ЭТАЛОННАЯ", "#2e7d32", "#e8f5e9", "Максимальная экспортная цена."
        elif e1 < 885 and e2 < 1.8:
            gr_name, c, bg, adv = "СРЕДНЯЯ / СТАНДАРТНАЯ (Urals)", "#1565c0", "#e3f2fd", "Стандартное сырье для НПЗ."
        else:
            gr_name, c, bg, adv = "ТЯЖЕЛАЯ / ВЫСОКОСЕРНИСТАЯ", "#ef6c00", "#fff3e0", "Требуется обессоливание и смешивание."
        show_card("КАЧЕСТВО И ЭКОНОМИКА", gr_name, f"Цена 1 тонны: <b>{price:.2f} тыс. руб.</b> | Суточная выручка: <b>{rev:,.1f} тыс. руб.</b>", f"<b>Рекомендация:</b> {adv}", c, bg)
