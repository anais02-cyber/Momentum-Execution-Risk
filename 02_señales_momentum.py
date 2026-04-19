"""
PROYECTO 1 — Backtesting Momentum con Execution Risk
D2–4: Construcción de señales momentum y portfolios long/short
===============================================================
Señales implementadas:
  1. MOM_12_1  : momentum clásico (Jegadeesh & Titman 1993) — retorno 12m excluyendo último mes
  2. MOM_1     : momentum de corto plazo — retorno del último mes
  3. MOM_REV   : reversión de corto plazo (señal inversa a MOM_1)

Metodología:
  - Ranking cross-sectional mensual
  - Portfolios por decil (D1=losers, D10=winners)
  - Long D10 / Short D1 → estrategia long/short market-neutral
  - Sin costos de transacción (se agregan en D6–7)

IMPORTANTE — Evitar look-ahead bias:
  - Todas las señales se calculan con datos HASTA el fin de mes t
  - El portfolio se forma al INICIO de mes t+1
  - Los retornos se miden durante el mes t+1
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
import os

warnings.filterwarnings("ignore")
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# ── 0. CARGA DE DATOS ────────────────────────────────────────────────────────
print("📂 Cargando datos de D1–D2...")
prices  = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
returns = pd.read_parquet(f"{DATA_DIR}/returns.parquet")
spy_ret = pd.read_parquet(f"{DATA_DIR}/spy_returns.parquet")["SPY"]

print(f"   Precios: {prices.shape}  |  Retornos: {returns.shape}")

# ── 1. RETORNOS MENSUALES ────────────────────────────────────────────────────
# Resampleamos a fin de mes usando el último precio disponible
# 'ME' = month-end frequency (pandas >= 2.2)
prices_monthly = prices.resample("ME").last()
ret_monthly    = prices_monthly.pct_change()  # retorno del mes

print(f"\n📅 Retornos mensuales: {ret_monthly.shape}")
print(f"   Desde {ret_monthly.index[0].date()} hasta {ret_monthly.index[-1].date()}")

# ── 2. CONSTRUCCIÓN DE SEÑALES MOMENTUM ─────────────────────────────────────
#
# SEÑAL 1: MOM_12_1 — momentum clásico (Jegadeesh & Titman 1993)
#   Retorno acumulado de los últimos 12 meses EXCLUYENDO el mes inmediato anterior.
#   Matemáticamente: retorno desde t-12 hasta t-1 (skip de 1 mes).
#   El skip-month evita el efecto de reversión de corto plazo.
#
#   Implementación:
#     - shift(1): excluimos el mes más reciente (skip-month)
#     - rolling(12).apply(prod): acumulamos 12 meses anteriores
#
print("\n🔧 Construyendo señales momentum...")

# Retornos desplazados (para evitar look-ahead bias y skip-month)
ret_skip1 = ret_monthly.shift(1)          # excluimos mes t (el "skip")

# MOM_12_1: producto de (1+r) en los 12 meses previos, excluyendo el skip
mom_12_1 = ret_skip1.rolling(window=12).apply(
    lambda x: np.prod(1 + x) - 1,
    raw=True
)
# Resultado disponible desde mes t → mide retorno de t-13 a t-2
# Se usa para formar portfolios en t+1 (sin look-ahead bias)

# SEÑAL 2: MOM_1 — momentum de corto plazo (retorno del último mes)
mom_1 = ret_monthly.shift(1)   # retorno del mes inmediatamente anterior

# SEÑAL 3: MOM_REV — reversión de corto plazo (inversa de MOM_1)
mom_rev = -mom_1               # contrarian signal

print(f"   MOM_12_1: {mom_12_1.notna().sum().sum():,} observaciones válidas")
print(f"   MOM_1:    {mom_1.notna().sum().sum():,} observaciones válidas")

# ── 3. RANKING CROSS-SECTIONAL Y DECILES ─────────────────────────────────────
#
# En cada mes, ordenamos todas las acciones de menor a mayor señal
# y las asignamos a uno de 10 deciles (D1=bottom 10%, D10=top 10%).
# El ranking es cross-sectional: cada acción se compara con sus pares en ese mes.
#
def rank_to_decile(series: pd.Series) -> pd.Series:
    """Convierte una serie de señales a deciles 1–10 (ignora NaN)."""
    valid = series.dropna()
    if len(valid) < 20:   # necesitamos suficientes acciones para deciles
        return pd.Series(np.nan, index=series.index)
    deciles = pd.qcut(valid.rank(method="first"), q=10,
                      labels=False, duplicates="drop") + 1
    return deciles.reindex(series.index)

def compute_decile_returns(signal: pd.DataFrame,
                           forward_ret: pd.DataFrame,
                           signal_name: str) -> pd.DataFrame:
    """
    Para cada mes, calcula el retorno promedio de cada decil.
    
    Parámetros:
    -----------
    signal      : DataFrame con la señal (calculada al fin de mes t)
    forward_ret : DataFrame con retornos del mes t+1 (período de tenencia)
    signal_name : nombre de la señal (para logs)
    
    Retorna:
    --------
    DataFrame con retornos mensuales por decil (columnas D1..D10)
    """
    # forward_ret[t] = retorno que se GANA en el mes t
    # signal[t-1]    = señal calculada con info disponible hasta fin de t-1
    # → alineamos: usamos signal.shift(0) ya que shift(1) ya fue aplicado arriba
    
    decil_rets = []
    
    for date in signal.index:
        sig_row = signal.loc[date]        # señal disponible al fin de mes `date`
        
        # Retorno forward: el mes SIGUIENTE a `date`
        future_dates = forward_ret.index[forward_ret.index > date]
        if len(future_dates) == 0:
            continue
        next_date = future_dates[0]
        ret_row = forward_ret.loc[next_date]
        
        # Calcular deciles
        deciles = rank_to_decile(sig_row)
        
        # Retorno promedio por decil (equal-weight dentro de cada decil)
        row_result = {"date": next_date}
        for d in range(1, 11):
            mask = deciles == d
            if mask.sum() > 0:
                row_result[f"D{d}"] = ret_row[mask].mean()
            else:
                row_result[f"D{d}"] = np.nan
        
        # Long-Short: comprar D10 (winners), vender D1 (losers)
        row_result["LS"] = row_result.get("D10", np.nan) - row_result.get("D1", np.nan)
        decil_rets.append(row_result)
    
    df = pd.DataFrame(decil_rets).set_index("date").dropna(how="all")
    print(f"   {signal_name}: {len(df)} meses con datos completos")
    return df

print("\n📊 Calculando retornos por decil...")
# ret_monthly ya es el retorno del mes en cuestión (no desplazado)
deciles_mom1201 = compute_decile_returns(mom_12_1, ret_monthly, "MOM_12_1")
deciles_mom1    = compute_decile_returns(mom_1,    ret_monthly, "MOM_1")
deciles_momrev  = compute_decile_returns(mom_rev,  ret_monthly, "MOM_REV")

# ── 4. MÉTRICAS DE PERFORMANCE ───────────────────────────────────────────────
def annualized_return(r: pd.Series) -> float:
    """Retorno anualizado a partir de retornos mensuales."""
    total = (1 + r.dropna()).prod()
    n_years = len(r.dropna()) / 12
    return total ** (1 / n_years) - 1

def sharpe_ratio(r: pd.Series, rf_annual: float = 0.02) -> float:
    """Sharpe ratio anualizado (rf mensual implícito)."""
    rf_monthly = (1 + rf_annual) ** (1/12) - 1
    excess = r.dropna() - rf_monthly
    return (excess.mean() / excess.std()) * np.sqrt(12)

def max_drawdown(r: pd.Series) -> float:
    """Máximo drawdown de la curva de equity."""
    cum = (1 + r.dropna()).cumprod()
    rolling_max = cum.cummax()
    dd = (cum - rolling_max) / rolling_max
    return dd.min()

def calmar_ratio(r: pd.Series) -> float:
    """Calmar ratio = retorno anualizado / |max drawdown|."""
    ann_ret = annualized_return(r)
    mdd = abs(max_drawdown(r))
    return ann_ret / mdd if mdd != 0 else np.nan

def compute_metrics(r: pd.Series, name: str) -> dict:
    return {
        "Estrategia": name,
        "Ret. anual (%)": round(annualized_return(r) * 100, 2),
        "Sharpe":         round(sharpe_ratio(r), 3),
        "Max DD (%)":     round(max_drawdown(r) * 100, 2),
        "Calmar":         round(calmar_ratio(r), 3),
        "N meses":        int(r.dropna().count()),
    }

# Retorno mensual del SPY para comparar
spy_monthly = spy_ret.resample("ME").apply(lambda x: (1+x).prod() - 1)

print("\n📈 Calculando métricas de performance bruta...")
results = []
for signal_name, df in [("MOM_12_1", deciles_mom1201),
                         ("MOM_1",    deciles_mom1),
                         ("MOM_REV",  deciles_momrev)]:
    ls_ret = df["LS"].dropna()
    results.append(compute_metrics(ls_ret, f"{signal_name} L/S"))

# SPY benchmark
spy_monthly_aligned = spy_monthly.loc[deciles_mom1201.index[0]:]
results.append(compute_metrics(spy_monthly_aligned, "SPY (benchmark)"))

metrics_df = pd.DataFrame(results).set_index("Estrategia")
print("\n" + metrics_df.to_string())

# ── 5. MOMENTUM CRASHES ──────────────────────────────────────────────────────
#
# Los momentum crashes ocurren cuando los mercados revierten bruscamente
# (típicamente tras bear markets). Los más conocidos: 2009 (rebote post-GFC)
# y 2020 (rebote post-COVID). En esos períodos, el portfolio long/short
# sufre pérdidas severas porque los "winners" caen y los "losers" rebotan.
#
ls_12_1 = deciles_mom1201["LS"]
crash_periods = {
    "2009 (rebote GFC)":   ("2009-03-01", "2009-09-30"),
    "2020 (rebote COVID)": ("2020-03-01", "2020-12-31"),
}

print("\n💥 Análisis de momentum crashes:")
for nombre, (ini, fin) in crash_periods.items():
    mask = (ls_12_1.index >= ini) & (ls_12_1.index <= fin)
    ret_periodo = ls_12_1[mask]
    cum_ret = (1 + ret_periodo).prod() - 1
    print(f"   {nombre}: retorno acumulado L/S = {cum_ret*100:.1f}%")

# ── 6. GUARDADO ──────────────────────────────────────────────────────────────
deciles_mom1201.to_parquet(f"{DATA_DIR}/deciles_mom1201.parquet")
deciles_mom1.to_parquet(f"{DATA_DIR}/deciles_mom1.parquet")
deciles_momrev.to_parquet(f"{DATA_DIR}/deciles_momrev.parquet")
metrics_df.to_csv(f"{DATA_DIR}/metrics_bruto.csv")
print(f"\n💾 Archivos guardados en /{DATA_DIR}/")

# ── 7. VISUALIZACIONES ───────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle("D2–D4: Señales Momentum — Performance Bruta (sin costos)",
             fontsize=13, fontweight="bold")

# Plot 1: retorno acumulado por decil (MOM_12_1)
ax = axes[0, 0]
cmap = plt.cm.RdYlGn
for i, col in enumerate([f"D{d}" for d in range(1, 11)]):
    cum = (1 + deciles_mom1201[col].dropna()).cumprod()
    color = cmap(i / 9)
    ax.plot(cum.index, cum.values, linewidth=0.9, color=color,
            label=col if col in ["D1", "D5", "D10"] else None)
ax.set_title("MOM_12_1: Retorno acumulado por decil")
ax.set_ylabel("Retorno acumulado")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 2: Long/Short equity curve + drawdown de las 3 señales
ax = axes[0, 1]
for sig_name, df, color in [
    ("MOM_12_1", deciles_mom1201, "steelblue"),
    ("MOM_1",    deciles_mom1,    "darkorange"),
    ("MOM_REV",  deciles_momrev,  "green"),
]:
    cum = (1 + df["LS"].dropna()).cumprod()
    ax.plot(cum.index, cum.values, linewidth=1.1, color=color, label=sig_name)
spy_cum = (1 + spy_monthly_aligned.dropna()).cumprod()
ax.plot(spy_cum.index, spy_cum.values, linewidth=1.2, color="black",
        linestyle="--", label="SPY", alpha=0.7)
ax.axhline(1, color="gray", linewidth=0.5, linestyle=":")
ax.set_title("Long/Short L1 vs L10 — 3 señales vs SPY")
ax.set_ylabel("Retorno acumulado")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 3: retorno promedio por decil (barra) — efecto momentum
ax = axes[1, 0]
decil_means = {
    f"D{d}": deciles_mom1201[f"D{d}"].mean() * 12 * 100  # anualizado
    for d in range(1, 11)
}
colors_bar = [plt.cm.RdYlGn(i/9) for i in range(10)]
ax.bar(decil_means.keys(), decil_means.values(), color=colors_bar, edgecolor="white")
ax.set_title("MOM_12_1: Retorno anual medio por decil")
ax.set_xlabel("Decil (D1=losers, D10=winners)")
ax.set_ylabel("Retorno anualizado (%)")
ax.axhline(0, color="black", linewidth=0.8)
ax.grid(axis="y", alpha=0.3)

# Plot 4: drawdown del L/S MOM_12_1 con crashes marcados
ax = axes[1, 1]
ls = deciles_mom1201["LS"].dropna()
cum_ls = (1 + ls).cumprod()
roll_max = cum_ls.cummax()
dd = (cum_ls - roll_max) / roll_max
ax.fill_between(dd.index, dd.values * 100, 0, color="red", alpha=0.4)
ax.plot(dd.index, dd.values * 100, color="darkred", linewidth=0.8)
ax.set_title("MOM_12_1 L/S — Drawdown (%)")
ax.set_ylabel("Drawdown (%)")
for nombre, (ini, fin) in crash_periods.items():
    ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin),
               alpha=0.2, color="orange",
               label=nombre.split(" ")[0])
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.tight_layout()
plt.savefig(f"{DATA_DIR}/d2_señales_momentum.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n📊 Gráfico guardado en data/d2_señales_momentum.png")

# ── 8. RESUMEN FINAL ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("RESUMEN D2–D4")
print("="*55)
print(metrics_df.to_string())
print("\nMomentum crashes identificados (MOM_12_1 L/S):")
for nombre, (ini, fin) in crash_periods.items():
    mask = (ls_12_1.index >= ini) & (ls_12_1.index <= fin)
    cum_ret = (1 + ls_12_1[mask]).prod() - 1
    print(f"  {nombre}: {cum_ret*100:.1f}%")
print("\n✅ D2–D4 completo. Siguiente paso: D6–7 costos de ejecución")
