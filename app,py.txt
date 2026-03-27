import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------
# CONFIGURACIÓN
# ---------------------------
st.set_page_config(page_title="Simulación M/M/1", layout="wide")

st.title("🚑 Centro de Emergencias - Simulación M/M/1")
st.markdown("Aplicación profesional para análisis de colas + simulación")

# ---------------------------
# SIDEBAR INPUTS
# ---------------------------
st.sidebar.header("⚙️ Parámetros")

lam = st.sidebar.number_input("Tasa de llegada λ (llamadas/hora)", value=18.0)
mu = st.sidebar.number_input("Tasa de servicio μ (llamadas/hora)", value=24.0)
t_umbral = st.sidebar.number_input("Tiempo umbral (min)", value=8.0)
n_min = st.sidebar.number_input("n mínimo para P(N ≥ n)", value=4)
sim_size = st.sidebar.slider("Número de simulaciones", 100, 5000, 500)

# ---------------------------
# VALIDACIÓN
# ---------------------------
if lam >= mu:
    st.error("⚠️ Sistema inestable (λ ≥ μ)")
    st.stop()

# ---------------------------
# FUNCIONES
# ---------------------------
def calcular_mm1(lam, mu):
    rho = lam / mu
    P0 = 1 - rho
    Lq = rho**2 / (1 - rho)
    L = rho / (1 - rho)
    Wq = Lq / lam
    W = L / lam
    return rho, P0, Lq, L, Wq, W

def prob_mayor_tiempo(mu, lam, t):
    return np.exp(-(mu - lam) * t)

def prob_acumulada(rho, n):
    return rho**n

def simulacion_mm1(lam, mu, size):
    np.random.seed(42)
    llegadas = np.random.exponential(1/lam, size)
    servicios = np.random.exponential(1/mu, size)

    inicio = np.zeros(size)
    fin = np.zeros(size)
    espera = np.zeros(size)

    for i in range(size):
        if i == 0:
            inicio[i] = llegadas[i]
        else:
            inicio[i] = max(llegadas[i] + inicio[i-1], fin[i-1])
        espera[i] = inicio[i] - (llegadas[i] + (inicio[i-1] if i>0 else 0))
        fin[i] = inicio[i] + servicios[i]

    df = pd.DataFrame({
        "Llegada": llegadas,
        "Servicio": servicios,
        "Inicio": inicio,
        "Fin": fin,
        "Espera": espera
    })
    return df

# ---------------------------
# CÁLCULOS
# ---------------------------
rho, P0, Lq, L, Wq, W = calcular_mm1(lam, mu)

Wq_min = Wq * 60
W_min = W * 60

P_ge_n = prob_acumulada(rho, n_min)
P_wait = prob_mayor_tiempo(mu, lam, t_umbral/60)

# ---------------------------
# RESULTADOS
# ---------------------------
st.header("📊 Resultados Teóricos")

col1, col2, col3 = st.columns(3)

col1.metric("Utilización ρ", f"{rho:.2f}")
col1.metric("P0", f"{P0:.2f}")

col2.metric("Lq", f"{Lq:.2f}")
col2.metric("L", f"{L:.2f}")

col3.metric("Wq (min)", f"{Wq_min:.2f}")
col3.metric("W (min)", f"{W_min:.2f}")

st.write(f"**P(N ≥ {n_min}) = {P_ge_n:.4f}**")
st.write(f"**P(espera > {t_umbral} min) = {P_wait:.4f}**")

# ---------------------------
# GRÁFICO 1
# ---------------------------
st.subheader("📈 Indicadores")
fig1, ax1 = plt.subplots()
valores = [L, Lq, W_min, Wq_min]
labels = ["L", "Lq", "W", "Wq"]
ax1.bar(labels, valores)
st.pyplot(fig1)

# ---------------------------
# GRÁFICO 2: PROBABILIDADES
# ---------------------------
st.subheader("📉 Probabilidad de estados")
n_vals = np.arange(0, 10)
P_n = (1 - rho) * (rho ** n_vals)

fig2, ax2 = plt.subplots()
ax2.plot(n_vals, P_n, marker='o')
ax2.set_xlabel("n")
ax2.set_ylabel("P(n)")
st.pyplot(fig2)

# ---------------------------
# SIMULACIÓN
# ---------------------------
st.header("🎲 Simulación Monte Carlo")

df_sim = simulacion_mm1(lam, mu, sim_size)

st.dataframe(df_sim.head())

st.write("Promedio espera simulada:", df_sim["Espera"].mean()*60)

# ---------------------------
# GRÁFICO 3: HISTOGRAMA
# ---------------------------
fig3, ax3 = plt.subplots()
ax3.hist(df_sim["Espera"]*60, bins=20)
ax3.set_title("Distribución de espera (min)")
st.pyplot(fig3)

# ---------------------------
# ANÁLISIS
# ---------------------------
st.header("🧠 Interpretación")

if rho < 0.5:
    estado = "🟢 Saludable"
elif rho < 0.8:
    estado = "🟡 Riesgo"
else:
    estado = "🔴 Peligroso"

st.write(f"Estado del sistema: **{estado}**")

st.markdown(f"""
- Utilización: {rho*100:.2f}%
- Espera promedio: {Wq_min:.2f} min
- Congestión ≥{n_min}: {P_ge_n*100:.2f}%

### Recomendación:
- Incrementar capacidad
- Automatizar atención
- Segundo operador en horas pico
""")

# ---------------------------
# ESCENARIOS
# ---------------------------
st.header("🔄 Análisis de escenarios")

mu_opt = mu + 5
lam_pes = lam + 5

rho_opt, _, _, _, Wq_opt, _ = calcular_mm1(lam, mu_opt)
rho_pes, _, _, _, Wq_pes, _ = calcular_mm1(lam_pes, mu)

st.write("Escenario optimista (μ ↑):", Wq_opt*60)
st.write("Escenario pesimista (λ ↑):", Wq_pes*60)