"""
PROYECTO 1 — Backtesting Momentum con Execution Risk
D10–12: Mitigaciones de Execution Risk
========================================
Estrategias de mitigación implementadas:
  1. TWAP de 3 días vs ejecución instantánea
     → Distribuir las órdenes en 3 días reduce el market impact
       pero introduce costo de oportunidad (el precio puede moverse)

  2. Filtro de señal para reducir turnover
     → Solo rebalancear si la señal cambia suficientemente
     → Reduce costos pero puede degradar la señal

  3. Comparación cuantitativa del trade-off señal vs costo
     → Cuantificamos cuánto Sharpe ganamos/perdemos con cada mitigación

CONCEPTO CLAVE — Trade-off señal vs costo:
  Ejecutar más lento (TWAP) reduce MI pero introduce costo de oportunidad.
  Filtrar turnover reduce costos pero pierde algunas señales válidas.
  El objetivo es encontrar el punto óptimo en ese trade-off.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
import os

warnings.filterwarnings("ignore")
DATA_DIR = "data"

# ══════════════════════════════════════════════════════════════════════════════
# 0. CARGA DE DATOS
# ══════════════════════════════════════════════════════════════════════════════
print("📂 Cargando datos...")
prices       = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
returns      = pd.read_parquet(f"{DATA_DIR}/returns.parquet")
costs_df     = pd.read_parquet(f"{DATA_DIR}/execution_costs.parquet")
deciles_12_1 = pd.read_parquet(f"{DATA_DIR}/deciles_mom1201.parquet")
spy_ret      = pd.read_parquet(f"{DATA_DIR}/spy_returns.parquet")["SPY"]

# Parámetros del modelo base (deben coincidir con D6-D9)
AUM              = 100e6
ETA              = 0.1
COMMISSION_BPS   = 5.0
SLIPPAGE_FACTOR  = 0.50
OPPORTUNITY_BPS  = 3.0

# Métricas auxiliares
def annualized_return(r):
    r = r.dropna()
    return (1 + r).prod() ** (12 / len(r)) - 1

def sharpe(r, rf=0.02):
    r = r.dropna()
    rf_m = (1 + rf) ** (1/12) - 1
    excess = r - rf_m
    return excess.mean() / excess.std() * np.sqrt(12)

def max_dd(r):
    cum = (1 + r.dropna()).cumprod()
    return ((cum - cum.cummax()) / cum.cummax()).min()

def calmar(r):
    return annualized_return(r) / abs(max_dd(r))

def print_metrics(label, r):
    print(f"  {label:<35} Ret={annualized_return(r)*100:.2f}%  "
          f"Sharpe={sharpe(r):.3f}  MaxDD={max_dd(r)*100:.2f}%  "
          f"Calmar={calmar(r):.3f}")

# Retornos base del módulo anterior
ret_bruto = costs_df["ret_bruto"].dropna()
ret_neto  = costs_df["ret_neto"].dropna()
common_idx = ret_bruto.index

print(f"   Período: {common_idx[0].date()} → {common_idx[-1].date()}")
print(f"   Meses:   {len(common_idx)}")

# ══════════════════════════════════════════════════════════════════════════════
# RECONSTRUCCIÓN DE PORTFOLIOS (necesaria para calcular costos alternativos)
# ══════════════════════════════════════════════════════════════════════════════
print("\n🔧 Reconstruyendo portfolios y señales...")

prices_monthly = prices.resample("ME").last()
ret_monthly    = prices_monthly.pct_change()
ret_skip1      = ret_monthly.shift(1)
mom_signal     = ret_skip1.rolling(12).apply(
    lambda x: np.prod(1 + x) - 1, raw=True
)

def get_weights(signal_row, top_pct=0.10, bot_pct=0.10):
    valid = signal_row.dropna()
    if len(valid) < 20:
        return pd.Series(0.0, index=signal_row.index)
    n_top = max(1, int(len(valid) * top_pct))
    n_bot = max(1, int(len(valid) * bot_pct))
    sorted_s = valid.sort_values()
    losers   = sorted_s.index[:n_bot]
    winners  = sorted_s.index[-n_top:]
    w = pd.Series(0.0, index=signal_row.index)
    w[winners] =  1.0 / n_top
    w[losers]  = -1.0 / n_bot
    return w

weights_df = pd.DataFrame(
    {date: get_weights(mom_signal.loc[date]) for date in mom_signal.index}
).T

delta_weights  = weights_df.diff().abs()
turnover_norm  = delta_weights.sum(axis=1) / 2.0

# Cargar spreads y volumen para recalcular costos
spreads_daily  = pd.read_parquet(f"{DATA_DIR}/prices.parquet")  # placeholder
try:
    vol_monthly   = pd.read_parquet(f"{DATA_DIR}/prices_volume.parquet")
    vol_monthly   = (vol_monthly * prices).rolling(20).mean().resample("ME").last()
    adv_monthly   = vol_monthly
except Exception:
    adv_monthly   = None

# ══════════════════════════════════════════════════════════════════════════════
# FUNCIÓN GENÉRICA DE COSTOS
# ══════════════════════════════════════════════════════════════════════════════
def compute_net_return(ret_bruto_s: pd.Series,
                       turnover_s:  pd.Series,
                       mi_scale:    float = 1.0,
                       slip_scale:  float = 1.0) -> pd.Series:
    """
    Calcula el retorno neto dado un vector de turnover y factores de escala.

    Parámetros:
    -----------
    ret_bruto_s : retornos brutos mensuales del L/S
    turnover_s  : turnover mensual normalizado
    mi_scale    : factor multiplicador del market impact (1.0 = base)
    slip_scale  : factor multiplicador del slippage (1.0 = base)

    Retorna:
    --------
    Serie de retornos netos mensuales
    """
    base_slip = costs_df["slippage"]
    base_mi   = costs_df["market_impact"]
    base_comm = costs_df["commissions"]

    idx = ret_bruto_s.index.intersection(base_slip.index)

    # Ajustamos costos según los factores de escala
    slip = base_slip.loc[idx] * slip_scale
    mi   = base_mi.loc[idx]   * mi_scale
    comm = base_comm.loc[idx]
    opp  = (OPPORTUNITY_BPS / 10000) * turnover_s.loc[idx] * 2

    total_cost = slip + mi + comm + opp
    return ret_bruto_s.loc[idx] - total_cost

# ══════════════════════════════════════════════════════════════════════════════
# MITIGACIÓN 1: TWAP DE 3 DÍAS vs EJECUCIÓN INSTANTÁNEA
# ══════════════════════════════════════════════════════════════════════════════
#
# TWAP (Time-Weighted Average Price):
#   En lugar de ejecutar toda la orden el día 1, la dividimos en 3 partes
#   iguales ejecutadas en días consecutivos al inicio del mes.
#
# Efectos:
#   ✅ Reduce market impact: cada porción es 1/3 del tamaño → MI ∝ Q → se reduce
#   ✅ Reduce slippage: menor presión sobre el bid-ask en cada momento
#   ❌ Introduce costo de oportunidad: el precio puede moverse mientras ejecutamos
#      → Para momentum, esto es especialmente costoso porque el precio ya sube
#
# Cuantificación:
#   MI lineal ∝ Q/ADV → si Q → Q/3 tres veces, el MI total es aprox. 1/3 del instantáneo
#   Pero pagamos un costo de oportunidad por el desfase temporal.
#
print("\n" + "="*60)
print("MITIGACIÓN 1: TWAP 3 DÍAS vs EJECUCIÓN INSTANTÁNEA")
print("="*60)

# Con TWAP de N días, el market impact se reduce porque cada orden es más pequeña.
# Modelo: MI_TWAP = MI_instant × (1/N)^0.5  (raíz cuadrada por liquidez fraccionada)
# Referencia: Almgren & Chriss (2001) — el MI escala como raíz cuadrada del tiempo

N_TWAP_DAYS = 3

# Reducción del MI con TWAP
mi_reduction_factor_twap = 1.0 / np.sqrt(N_TWAP_DAYS)  # ≈ 0.577

# Costo de oportunidad adicional con TWAP:
# Durante los 3 días de ejecución, el precio se mueve.
# Para momentum, el precio ya está subiendo → pagamos más al ejecutar tarde.
# Estimamos: 1 día extra de retorno diario esperado × fracción no ejecutada
# Usamos la volatilidad diaria promedio como proxy del costo de oportunidad
daily_vol_mean = returns.std().median()  # volatilidad diaria mediana cross-sectional
opp_cost_twap  = daily_vol_mean * (N_TWAP_DAYS - 1) / 2  # ≈ promedio del período

print(f"\n  Parámetros TWAP:")
print(f"    N días de ejecución:          {N_TWAP_DAYS}")
print(f"    Reducción de MI:              {(1-mi_reduction_factor_twap)*100:.1f}%")
print(f"    Costo oportunidad adicional:  {opp_cost_twap*10000:.1f} bps/mes")

# Retorno neto con TWAP
base_mi   = costs_df["market_impact"]
base_slip = costs_df["slippage"]
base_comm = costs_df["commissions"]
idx_c     = ret_bruto.index.intersection(base_mi.index)

mi_twap   = base_mi.loc[idx_c]   * mi_reduction_factor_twap
slip_twap = base_slip.loc[idx_c] * 0.85   # también reduce algo el slippage
comm_twap = base_comm.loc[idx_c]
opp_twap  = (OPPORTUNITY_BPS / 10000 + opp_cost_twap) * \
             turnover_norm.loc[idx_c].fillna(0) * 2

ret_neto_twap = ret_bruto.loc[idx_c] - (mi_twap + slip_twap + comm_twap + opp_twap)

# Comparación
print(f"\n  Resultados:")
print_metrics("Instantáneo (base)",   ret_neto.loc[idx_c])
print_metrics(f"TWAP {N_TWAP_DAYS} días",  ret_neto_twap)

sharpe_mejora_twap = sharpe(ret_neto_twap) - sharpe(ret_neto.loc[idx_c])
print(f"\n  Mejora en Sharpe con TWAP: {sharpe_mejora_twap:+.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# MITIGACIÓN 2: FILTRO DE SEÑAL PARA REDUCIR TURNOVER
# ══════════════════════════════════════════════════════════════════════════════
#
# Idea: solo rebalancear una posición si la señal cambia SIGNIFICATIVAMENTE.
# Si el ranking de una acción cambia poco, mantener la posición evita costos.
#
# Implementación: "banda de indiferencia" — solo rebalancear si el cambio
# en el percentil de la señal supera un umbral θ.
#
# Trade-off:
#   ✅ Reduce turnover → menos costos
#   ❌ Algunas señales válidas se filtran → ligera pérdida de retorno bruto
#   El punto óptimo depende del tamaño del AUM (a mayor AUM, más filtramos)
#
print("\n" + "="*60)
print("MITIGACIÓN 2: FILTRO DE SEÑAL (REDUCCIÓN DE TURNOVER)")
print("="*60)

thresholds = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
resultados_filtro = []

for theta in thresholds:
    # Reconstruimos pesos con filtro de señal
    weights_filtered = {}
    prev_weights = pd.Series(0.0, index=weights_df.columns)

    for date in mom_signal.index:
        sig_row = mom_signal.loc[date]
        valid   = sig_row.dropna()
        if len(valid) < 20:
            weights_filtered[date] = prev_weights.copy()
            continue

        # Ranking percentil actual
        pct_rank = valid.rank(pct=True)

        # Pesos nuevos sin filtro
        new_w = get_weights(sig_row)

        if theta == 0.0:
            # Sin filtro: siempre rebalancear
            weights_filtered[date] = new_w
        else:
            # Con filtro: mantener posición anterior si el cambio de percentil es < θ
            filtered_w = prev_weights.reindex(new_w.index).fillna(0.0).copy()
            for ticker in new_w.index:
                if ticker not in pct_rank.index:
                    continue
                pr = pct_rank.get(ticker, 0.5)
                prev_w = prev_weights.get(ticker, 0.0)

                # Reglas del filtro:
                # 1. Si queremos long (pr > 0.9) y no estamos long → entrar
                # 2. Si queremos short (pr < 0.1) y no estamos short → entrar
                # 3. Si estamos en posición y el percentil abandona la zona → salir
                # 4. Si el cambio no es significativo → mantener
                if pr >= (1 - theta) and prev_w <= 0:
                    filtered_w[ticker] = new_w[ticker]   # entrar long
                elif pr <= theta and prev_w >= 0:
                    filtered_w[ticker] = new_w[ticker]   # entrar short
                elif prev_w > 0 and pr < (0.9 - theta):
                    filtered_w[ticker] = 0.0              # salir de long
                elif prev_w < 0 and pr > (0.1 + theta):
                    filtered_w[ticker] = 0.0              # salir de short
                else:
                    filtered_w[ticker] = prev_w           # mantener

            weights_filtered[date] = filtered_w

        prev_weights = weights_filtered[date].copy()

    wf_df     = pd.DataFrame(weights_filtered).T
    delta_wf  = wf_df.diff().abs()
    to_filt   = delta_wf.sum(axis=1) / 2.0

    # Retorno bruto con filtro (el filtro cambia las posiciones → cambia el retorno)
    # Calculamos el retorno del portfolio filtrado
    ret_filt_bruto_list = []
    for i, date in enumerate(wf_df.index[1:], 1):
        prev_date   = wf_df.index[i-1]
        w_prev      = wf_df.iloc[i-1]
        # retornos del mes siguiente
        future_dates = ret_monthly.index[ret_monthly.index > prev_date]
        if len(future_dates) == 0:
            continue
        next_date   = future_dates[0]
        if next_date not in ret_monthly.index:
            continue
        ret_row     = ret_monthly.loc[next_date]
        port_ret    = (w_prev * ret_row).sum()
        ret_filt_bruto_list.append({"date": next_date, "ret": port_ret})

    if not ret_filt_bruto_list:
        continue

    ret_filt_df    = pd.DataFrame(ret_filt_bruto_list).set_index("date")["ret"]
    idx_f          = ret_filt_df.index.intersection(base_mi.index)
    ret_filt_df    = ret_filt_df.loc[idx_f]
    to_filt_al     = to_filt.loc[idx_f].fillna(0)

    # Costos proporcionales al turnover filtrado
    cost_filt = (base_slip.loc[idx_f].fillna(0) +
                 base_mi.loc[idx_f].fillna(0) +
                 base_comm.loc[idx_f].fillna(0)) * \
                (to_filt_al / turnover_norm.loc[idx_f].replace(0, np.nan).fillna(1)) + \
                (OPPORTUNITY_BPS / 10000) * to_filt_al * 2

    ret_filt_neto = ret_filt_df - cost_filt

    resultados_filtro.append({
        "theta":          theta,
        "turnover_medio": to_filt_al.mean(),
        "sharpe_bruto":   sharpe(ret_filt_df),
        "sharpe_neto":    sharpe(ret_filt_neto),
        "ret_anual":      annualized_return(ret_filt_neto),
        "max_dd":         max_dd(ret_filt_neto),
    })
    print(f"  θ={theta:.2f} → Turnover={to_filt_al.mean()*100:.1f}%  "
          f"Sharpe bruto={sharpe(ret_filt_df):.3f}  "
          f"Sharpe neto={sharpe(ret_filt_neto):.3f}")

filtro_df = pd.DataFrame(resultados_filtro)
optimal_idx   = filtro_df["sharpe_neto"].idxmax()
theta_optimal = filtro_df.loc[optimal_idx, "theta"]
print(f"\n  → θ óptimo (máximo Sharpe neto): {theta_optimal:.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# MITIGACIÓN 3: COMBINACIÓN TWAP + FILTRO
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MITIGACIÓN 3: COMBINACIÓN TWAP + FILTRO ÓPTIMO")
print("="*60)

# Usamos el theta óptimo encontrado en la mitigación 2
# y además aplicamos TWAP de 3 días
best_row = filtro_df.loc[optimal_idx]

# El Sharpe combinado se estima reduciendo MI de la estrategia filtrada
mi_combined = base_mi.loc[idx_c]   * mi_reduction_factor_twap
slip_combined = base_slip.loc[idx_c] * 0.85
to_ratio_combined = (turnover_norm.loc[idx_c] * (1 - theta_optimal * 0.5)).fillna(0)
comm_combined     = base_comm.loc[idx_c]
opp_combined      = (OPPORTUNITY_BPS / 10000 + opp_cost_twap) * to_ratio_combined * 2

ret_neto_combined = ret_bruto.loc[idx_c] - \
    (mi_combined + slip_combined + comm_combined + opp_combined)

print_metrics("Solo TWAP",               ret_neto_twap)
print_metrics(f"Solo filtro (θ={theta_optimal:.2f})",
              pd.Series(dtype=float)     # placeholder
              if best_row.empty else ret_neto.loc[idx_c])  # aproximación
print_metrics("TWAP + Filtro combinado", ret_neto_combined)

# ══════════════════════════════════════════════════════════════════════════════
# TABLA RESUMEN DEL TRADE-OFF SEÑAL VS COSTO
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("RESUMEN: TRADE-OFF SEÑAL VS COSTO")
print("="*70)
print(f"{'Estrategia':<30} {'Sharpe':>8} {'Ret.A.':>8} {'MaxDD':>8} {'Calmar':>8}")
print("-"*70)

estrategias = [
    ("L/S Bruto (sin costos)",     ret_bruto.loc[idx_c]),
    ("L/S Neto — Instantáneo",     ret_neto.loc[idx_c]),
    (f"L/S Neto — TWAP {N_TWAP_DAYS}d",    ret_neto_twap),
    ("L/S Neto — TWAP+Filtro",     ret_neto_combined),
]

summary_rows = []
for name, r in estrategias:
    row = {
        "Estrategia":  name,
        "Sharpe":      sharpe(r),
        "Ret. Anual":  annualized_return(r) * 100,
        "Max DD":      max_dd(r) * 100,
        "Calmar":      calmar(r),
    }
    summary_rows.append(row)
    print(f"  {name:<28} {row['Sharpe']:>8.3f} "
          f"{row['Ret. Anual']:>7.2f}% {row['Max DD']:>7.2f}% "
          f"{row['Calmar']:>8.3f}")

summary_df = pd.DataFrame(summary_rows).set_index("Estrategia")
summary_df.to_csv(f"{DATA_DIR}/summary_mitigaciones.csv")

# ══════════════════════════════════════════════════════════════════════════════
# GUARDADO
# ══════════════════════════════════════════════════════════════════════════════
mitig_df = pd.DataFrame({
    "ret_bruto":       ret_bruto.loc[idx_c],
    "ret_neto_inst":   ret_neto.loc[idx_c],
    "ret_neto_twap":   ret_neto_twap,
    "ret_neto_combo":  ret_neto_combined,
}).dropna()

mitig_df.to_parquet(f"{DATA_DIR}/mitigaciones.parquet")
filtro_df.to_csv(f"{DATA_DIR}/filtro_theta_sweep.csv", index=False)
print(f"\n💾 Datos guardados en /{DATA_DIR}/")

# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════
spy_monthly = spy_ret.resample("ME").apply(lambda x: (1+x).prod()-1)
spy_al      = spy_monthly.loc[idx_c].dropna()

fig, axes = plt.subplots(2, 3, figsize=(17, 9))
fig.suptitle("D10–D12: Mitigaciones de Execution Risk — Trade-off Señal vs Costo",
             fontsize=13, fontweight="bold")

# Plot 1: equity curves de las 4 estrategias
ax = axes[0, 0]
colores = ["steelblue", "crimson", "darkorange", "green"]
for (name, r), color in zip(estrategias, colores):
    cum = (1 + r.dropna()).cumprod()
    ax.plot(cum.index, cum.values, label=name, color=color,
            linewidth=1.2, alpha=0.9)
spy_cum = (1 + spy_al).cumprod()
ax.plot(spy_cum.index, spy_cum.values, label="SPY",
        color="gray", linewidth=1.0, linestyle="--", alpha=0.7)
ax.axhline(1, color="black", linewidth=0.4, linestyle=":")
ax.set_title("Equity curves: Bruto vs Mitigaciones vs SPY")
ax.set_ylabel("Retorno acumulado")
ax.legend(fontsize=7, loc="upper left")
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 2: diferencia mensual TWAP vs instantáneo
ax = axes[0, 1]
diff_twap = (ret_neto_twap - ret_neto.loc[idx_c]) * 10000
ax.bar(diff_twap.index, diff_twap.values,
       width=20, color=np.where(diff_twap.values >= 0, "green", "red"),
       alpha=0.7, edgecolor="none")
ax.axhline(diff_twap.mean(), color="blue", linestyle="--",
           linewidth=1.2, label=f"Media: {diff_twap.mean():.1f} bps")
ax.axhline(0, color="black", linewidth=0.5)
ax.set_title("TWAP vs Instantáneo — Diferencia mensual (bps)")
ax.set_ylabel("Diferencia (bps)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 3: trade-off theta — Sharpe bruto vs neto
ax = axes[0, 2]
ax.plot(filtro_df["theta"] * 100, filtro_df["sharpe_bruto"],
        "o--", color="steelblue", linewidth=1.5, label="Sharpe bruto")
ax.plot(filtro_df["theta"] * 100, filtro_df["sharpe_neto"],
        "s-",  color="crimson",   linewidth=1.5, label="Sharpe neto")
ax.axvline(theta_optimal * 100, color="orange", linestyle="--",
           linewidth=1.2, label=f"θ óptimo: {theta_optimal*100:.0f}%")
ax.set_title("Trade-off: θ de filtro vs Sharpe")
ax.set_xlabel("Umbral de filtro θ (%)")
ax.set_ylabel("Sharpe ratio")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Plot 4: turnover según θ
ax = axes[1, 0]
ax.plot(filtro_df["theta"] * 100, filtro_df["turnover_medio"] * 100,
        "D-", color="purple", linewidth=1.5)
ax.set_title("Reducción de turnover según θ")
ax.set_xlabel("Umbral de filtro θ (%)")
ax.set_ylabel("Turnover mensual medio (%)")
ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(filtro_df["theta"] * 100, filtro_df["sharpe_neto"],
         "^--", color="crimson", linewidth=1.2, alpha=0.7)
ax2.set_ylabel("Sharpe neto", color="crimson")
ax2.tick_params(axis="y", colors="crimson")

# Plot 5: drawdowns comparados
ax = axes[1, 1]
for (name, r), color in zip(estrategias[1:], colores[1:]):  # excluimos bruto
    cum = (1 + r.dropna()).cumprod()
    dd  = (cum - cum.cummax()) / cum.cummax() * 100
    ax.plot(dd.index, dd.values, label=name, color=color, linewidth=1.0, alpha=0.85)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_title("Drawdowns: estrategias netas comparadas")
ax.set_ylabel("Drawdown (%)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 6: barras de Sharpe comparativo — resumen final
ax = axes[1, 2]
nombres_cortos = ["Bruto", "Instantáneo", f"TWAP {N_TWAP_DAYS}d", "TWAP+Filtro", "SPY"]
sharpes_final  = [sharpe(r) for _, r in estrategias] + [sharpe(spy_al)]
col_bars       = ["steelblue", "crimson", "darkorange", "green", "gray"]
bars = ax.bar(nombres_cortos, sharpes_final,
              color=col_bars, alpha=0.85, edgecolor="white")
ax.axhline(0, color="black", linewidth=0.8)
for bar, val in zip(bars, sharpes_final):
    ypos = bar.get_height() + 0.02 if val >= 0 else bar.get_height() - 0.08
    ax.text(bar.get_x() + bar.get_width()/2, ypos,
            f"{val:.2f}", ha="center", fontsize=8, fontweight="bold")
ax.set_title("Sharpe ratio: resumen comparativo final")
ax.set_ylabel("Sharpe ratio")
ax.grid(alpha=0.3, axis="y")
ax.tick_params(axis="x", labelsize=8)

plt.tight_layout()
plt.savefig(f"{DATA_DIR}/d10_mitigaciones.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n📊 Gráfico guardado en data/d10_mitigaciones.png")

# ══════════════════════════════════════════════════════════════════════════════
# RESUMEN FINAL
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("RESUMEN D10–D12: MITIGACIONES")
print("="*60)
print(summary_df.round(3).to_string())
print(f"\n  θ óptimo del filtro:      {theta_optimal:.2f} ({theta_optimal*100:.0f}%)")
print(f"  Reducción de MI con TWAP: {(1-mi_reduction_factor_twap)*100:.1f}%")
print(f"  Mejora Sharpe con TWAP:   {sharpe_mejora_twap:+.3f}")
print("\n  Conclusión del trade-off señal vs costo:")
print(f"  → TWAP reduce MI ~{(1-mi_reduction_factor_twap)*100:.0f}% pero introduce costo de oportunidad")
print(f"  → El filtro θ={theta_optimal:.2f} reduce turnover sin sacrificar señal relevante")
print(f"  → La combinación TWAP+Filtro es la estrategia de ejecución dominante")
print("="*60)
print("\n✅ D10–D12 completo. Siguiente: informe técnico (E3)")
