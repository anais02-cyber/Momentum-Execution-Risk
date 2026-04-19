"""
PROYECTO 1 — Backtesting Momentum con Execution Risk
D6–D9: Módulo de Execution Risk (Entregable E2)
=================================================
Componentes implementados:
  1. Slippage proporcional al spread bid-ask (Corwin-Schultz 2012)
  2. Comisiones fijas por transacción
  3. Turnover mensual del portfolio
  4. Market impact lineal (modelo simplificado Almgren-Chriss)
  5. Implementation Shortfall (Perold 1988)
  6. P&L neto de todos los costos

NOTA METODOLÓGICA:
  Sin Bloomberg, estimamos el spread bid-ask con el estimador
  Corwin-Schultz (2012), que usa solo precios High-Low diarios.
  Es una aproximación ampliamente usada en la literatura académica.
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

# ══════════════════════════════════════════════════════════════════════════════
# PARÁMETROS DEL MODELO DE COSTOS
# ══════════════════════════════════════════════════════════════════════════════
COMMISSION_BPS    = 5.0    # comisión fija: 5 bps por lado (0.05%)
SLIPPAGE_FACTOR   = 0.50   # pagamos el 50% del spread bid-ask estimado
ETA               = 0.1    # coeficiente de market impact (η en la fórmula)
AUM               = 100e6  # AUM supuesto: USD 100 millones
AVG_ADV_FRACTION  = 0.002  # fracción máxima del ADV que podemos operar sin impacto severo

# ══════════════════════════════════════════════════════════════════════════════
# 0. CARGA DE DATOS
# ══════════════════════════════════════════════════════════════════════════════
print("📂 Cargando datos...")
prices        = pd.read_parquet(f"{DATA_DIR}/prices.parquet")
returns       = pd.read_parquet(f"{DATA_DIR}/returns.parquet")
deciles_12_1  = pd.read_parquet(f"{DATA_DIR}/deciles_mom1201.parquet")
spy_ret       = pd.read_parquet(f"{DATA_DIR}/spy_returns.parquet")["SPY"]

print(f"   Precios: {prices.shape}  |  Deciles: {deciles_12_1.shape}")

# ══════════════════════════════════════════════════════════════════════════════
# 1. ESTIMACIÓN DE SPREAD BID-ASK (CORWIN-SCHULTZ 2012)
# ══════════════════════════════════════════════════════════════════════════════
#
# El estimador Corwin-Schultz (CS) aproxima el spread efectivo usando
# solo precios High y Low diarios. La intuición: el rango H-L de un día
# refleja tanto volatilidad como el spread implícito en cada transacción.
#
# Fórmula:
#   S = 2(e^α - 1) / (1 + e^α)
#   donde α se estima a partir de los rangos diarios y del rango de 2 días.
#
# Referencia: Corwin & Schultz (2012), "A Simple Way to Estimate Bid-Ask
# Spreads from Daily High and Low Prices", Journal of Finance.
#
def corwin_schultz_spread(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    """
    Estima el spread bid-ask diario usando el método Corwin-Schultz (2012).
    
    Parámetros:
    -----------
    high : DataFrame con precios máximos diarios
    low  : DataFrame con precios mínimos diarios
    
    Retorna:
    --------
    DataFrame con spread estimado (como fracción del precio, e.g. 0.002 = 20bps)
    """
    # β: suma de cuadrados del log-rango de dos días consecutivos
    log_hl   = np.log(high / low) ** 2
    beta     = log_hl + log_hl.shift(1)

    # γ: cuadrado del log-rango de los dos días combinados
    high_2d  = pd.concat([high, high.shift(1)], axis=0).groupby(level=0).max()
    low_2d   = pd.concat([low,  low.shift(1)],  axis=0).groupby(level=0).min()
    # Alternativa más simple y equivalente:
    high_2d  = high.rolling(2).max()
    low_2d   = low.rolling(2).min()
    gamma    = np.log(high_2d / low_2d) ** 2

    # α: parámetro intermedio
    k2       = (8 / np.pi) ** 0.5
    alpha    = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) \
               - np.sqrt(gamma / (3 - 2 * np.sqrt(2)))

    # Spread como fracción del precio mid
    spread   = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))

    # Valores negativos son artefactos numéricos → los llevamos a 0
    spread   = spread.clip(lower=0)

    return spread

# Necesitamos High y Low — los descargamos si no están guardados
high_path = f"{DATA_DIR}/prices_high.parquet"
low_path  = f"{DATA_DIR}/prices_low.parquet"

if os.path.exists(high_path) and os.path.exists(low_path):
    print("📂 Cargando High/Low desde caché...")
    prices_high = pd.read_parquet(high_path)
    prices_low  = pd.read_parquet(low_path)
else:
    print("📡 Descargando precios High/Low (necesario para Corwin-Schultz)...")
    import yfinance as yf
    tickers = prices.columns.tolist()
    raw_hl = yf.download(
        tickers,
        start="2010-01-01",
        end="2023-12-31",
        auto_adjust=True,
        progress=True,
        threads=True,
    )
    prices_high = raw_hl["High"][tickers].reindex(columns=prices.columns)
    prices_low  = raw_hl["Low"][tickers].reindex(columns=prices.columns)

    # Misma limpieza que en D1
    prices_high = prices_high.ffill(limit=5)
    prices_low  = prices_low.ffill(limit=5)

    prices_high.to_parquet(high_path)
    prices_low.to_parquet(low_path)
    print("   💾 High/Low guardados en caché")

print("\n🔧 Estimando spreads bid-ask (Corwin-Schultz)...")
spreads_daily = corwin_schultz_spread(prices_high, prices_low)

# Resampleamos a fin de mes: usamos la MEDIANA mensual (más robusta que la media)
spreads_monthly = spreads_daily.resample("ME").median()
spreads_monthly = spreads_monthly.reindex(columns=prices.columns)

# Estadísticas descriptivas del spread estimado
spread_cross = spreads_monthly.median(axis=1)
print(f"   Spread mediano (cross-seccional, todo el período): "
      f"{spread_cross.median()*10000:.1f} bps")
print(f"   Spread máximo (meses de crisis):                  "
      f"{spread_cross.max()*10000:.1f} bps")

# ══════════════════════════════════════════════════════════════════════════════
# 2. RECONSTRUCCIÓN DE PORTFOLIOS MENSUALES
# ══════════════════════════════════════════════════════════════════════════════
#
# Para calcular costos necesitamos saber QUÉ acciones entran/salen cada mes.
# Reconstruimos el portfolio long/short de MOM_12_1:
#   - Long: decil 10 (top 10% de winners)
#   - Short: decil 1 (bottom 10% de losers)
#
print("\n📊 Reconstruyendo portfolios mensuales L/S...")

prices_monthly = prices.resample("ME").last()
ret_monthly    = prices_monthly.pct_change()
ret_skip1      = ret_monthly.shift(1)
mom_12_1_signal = ret_skip1.rolling(window=12).apply(
    lambda x: np.prod(1 + x) - 1, raw=True
)

def get_portfolio_weights(signal_row: pd.Series,
                          top_pct: float = 0.10,
                          bot_pct: float = 0.10) -> pd.Series:
    """
    Asigna pesos +1/N_long a winners y -1/N_short a losers.
    El portfolio es dollar-neutral (igual capital long y short).
    
    Parámetros:
    -----------
    signal_row : señal cross-sectional en un mes dado
    top_pct    : fracción de acciones en el decil ganador
    bot_pct    : fracción de acciones en el decil perdedor
    
    Retorna:
    --------
    Serie con pesos (positivos=long, negativos=short, 0=sin posición)
    """
    valid = signal_row.dropna()
    if len(valid) < 20:
        return pd.Series(0.0, index=signal_row.index)

    n_top = max(1, int(len(valid) * top_pct))
    n_bot = max(1, int(len(valid) * bot_pct))

    sorted_tickers = valid.sort_values()
    losers  = sorted_tickers.index[:n_bot]   # los peores
    winners = sorted_tickers.index[-n_top:]  # los mejores

    weights = pd.Series(0.0, index=signal_row.index)
    weights[winners] = 1.0 / n_top    # long equal-weight
    weights[losers]  = -1.0 / n_bot   # short equal-weight

    return weights

# Construimos la serie de pesos para cada mes
weights_series = {}
for date in mom_12_1_signal.index:
    w = get_portfolio_weights(mom_12_1_signal.loc[date])
    weights_series[date] = w

weights_df = pd.DataFrame(weights_series).T  # filas=fechas, cols=tickers

# ══════════════════════════════════════════════════════════════════════════════
# 3. TURNOVER MENSUAL
# ══════════════════════════════════════════════════════════════════════════════
#
# Turnover = suma de cambios absolutos en pesos entre rebalanceos.
# Un turnover del 100% significa que renovamos todo el portfolio cada mes.
# En momentum de largo plazo, el turnover típico es 20-40% mensual.
#
print("\n📐 Calculando turnover mensual...")

delta_weights = weights_df.diff().abs()
turnover      = delta_weights.sum(axis=1)  # turnover total por mes

# Normalizamos: el L/S tiene 2 unidades de capital (1 long + 1 short)
# Dividimos por 2 para expresar como fracción del capital total
turnover_norm = turnover / 2.0

print(f"   Turnover mensual medio:   {turnover_norm.mean()*100:.1f}%")
print(f"   Turnover mensual mediano: {turnover_norm.median()*100:.1f}%")
print(f"   Turnover anualizado:      {turnover_norm.mean()*12*100:.0f}%")

# ══════════════════════════════════════════════════════════════════════════════
# 4. COSTO DE SLIPPAGE
# ══════════════════════════════════════════════════════════════════════════════
#
# Slippage = fracción del spread bid-ask que pagamos al cruzar el mercado.
# Asumimos que pagamos el 50% del spread quoted (half-spread).
# Se aplica solo a las acciones que se OPERAN en el rebalanceo (delta_weights > 0).
#
print("\n💸 Calculando costos de slippage...")

# Spread mensual de las acciones en portfolio (promedio ponderado por |delta_weight|)
def weighted_spread(delta_w_row: pd.Series, spread_row: pd.Series) -> float:
    """Spread promedio ponderado por el tamaño de la operación."""
    mask = delta_w_row > 0
    if mask.sum() == 0:
        return 0.0
    weights_op  = delta_w_row[mask]
    spreads_op  = spread_row.reindex(delta_w_row[mask].index).fillna(spread_row.median())
    return (weights_op * spreads_op).sum() / weights_op.sum()

slippage_monthly = pd.Series(index=delta_weights.index, dtype=float)
for date in delta_weights.index:
    if date not in spreads_monthly.index:
        slippage_monthly[date] = 0.0
        continue
    spread_row  = spreads_monthly.loc[date]
    delta_row   = delta_weights.loc[date]
    avg_spread  = weighted_spread(delta_row, spread_row)
    # Costo = fracción del spread × turnover × factor de slippage
    slippage_monthly[date] = avg_spread * SLIPPAGE_FACTOR * turnover_norm.loc[date] * 2

print(f"   Slippage mensual medio:   {slippage_monthly.mean()*10000:.2f} bps")
print(f"   Slippage anualizado:      {slippage_monthly.mean()*12*10000:.0f} bps")

# ══════════════════════════════════════════════════════════════════════════════
# 5. COMISIONES
# ══════════════════════════════════════════════════════════════════════════════
#
# Comisión plana de COMMISSION_BPS bps por cada "lado" operado.
# Se aplica sobre el volumen operado (turnover × capital).
#
commission_monthly = (COMMISSION_BPS / 10000) * turnover_norm * 2
print(f"\n💸 Comisiones:")
print(f"   Comisión por operación:   {COMMISSION_BPS:.0f} bps")
print(f"   Comisión mensual media:   {commission_monthly.mean()*10000:.2f} bps")
print(f"   Comisión anualizada:      {commission_monthly.mean()*12*10000:.0f} bps")

# ══════════════════════════════════════════════════════════════════════════════
# 6. MARKET IMPACT (MODELO LINEAL SIMPLIFICADO)
# ══════════════════════════════════════════════════════════════════════════════
#
# MI = η × (Q / ADV) × σ
#
# Donde:
#   η   = coeficiente de impacto (calibrado empíricamente, típico 0.1)
#   Q   = tamaño de la orden en dólares
#   ADV = volumen diario promedio en dólares (Average Daily Volume)
#   σ   = volatilidad diaria del activo
#
# La intuición: cuanto mayor es la orden relativa al volumen del mercado,
# más se mueve el precio en nuestra contra antes de que se ejecute.
#
print("\n📉 Calculando market impact...")

# Estimamos ADV usando volumen × precio (aproximado con datos disponibles)
# Como yfinance da volumen en acciones, multiplicamos por precio de cierre
vol_path = f"{DATA_DIR}/prices_volume.parquet"
if os.path.exists(vol_path):
    volume_df = pd.read_parquet(vol_path)
else:
    import yfinance as yf
    tickers = prices.columns.tolist()
    raw_vol = yf.download(
        tickers,
        start="2010-01-01",
        end="2023-12-31",
        auto_adjust=True,
        progress=True,
        threads=True,
    )
    volume_df = raw_vol["Volume"][tickers].reindex(columns=prices.columns)
    volume_df.to_parquet(vol_path)

# ADV en dólares: volumen × precio (rolling 20 días = ~1 mes)
dollar_volume = volume_df * prices
adv_20d       = dollar_volume.rolling(20).mean()
adv_monthly   = adv_20d.resample("ME").last()

# Volatilidad diaria realizada → mensual
vol_daily    = returns.rolling(20).std()
vol_monthly  = vol_daily.resample("ME").last()

# Tamaño de cada orden: AUM × |delta_weight| por acción
# (cuánto capital en dólares movemos en cada acción)
n_tickers_active = (delta_weights > 0).sum(axis=1).replace(0, np.nan)
order_size_per_stock = (AUM * delta_weights) / n_tickers_active.values[:, None]

# Market impact por acción y mes
def compute_mi_row(date, delta_row, adv_row, vol_row):
    """Calcula el market impact promedio ponderado para un mes."""
    mask = delta_row > 0
    if mask.sum() == 0:
        return 0.0
    order_sizes = AUM * delta_row[mask]
    adv_vals    = adv_row.reindex(delta_row[mask].index).replace(0, np.nan).fillna(1e6)
    vol_vals    = vol_row.reindex(delta_row[mask].index).fillna(vol_row.median())
    # MI individual
    mi_individual = ETA * (order_sizes / adv_vals) * vol_vals
    # Promedio ponderado por tamaño de orden
    total_order = order_sizes.sum()
    if total_order == 0:
        return 0.0
    return (mi_individual * order_sizes).sum() / total_order

market_impact_monthly = pd.Series(index=delta_weights.index, dtype=float)
for date in delta_weights.index:
    if date not in adv_monthly.index or date not in vol_monthly.index:
        market_impact_monthly[date] = 0.0
        continue
    market_impact_monthly[date] = compute_mi_row(
        date,
        delta_weights.loc[date],
        adv_monthly.loc[date],
        vol_monthly.loc[date],
    )

# Aplicamos solo al turnover operado
market_impact_monthly = market_impact_monthly * turnover_norm * 2

print(f"   AUM supuesto:             USD {AUM/1e6:.0f}M")
print(f"   η (coef. impacto):        {ETA}")
print(f"   MI mensual medio:         {market_impact_monthly.mean()*10000:.2f} bps")
print(f"   MI anualizado:            {market_impact_monthly.mean()*12*10000:.0f} bps")

# ══════════════════════════════════════════════════════════════════════════════
# 7. IMPLEMENTATION SHORTFALL (PEROLD 1988)
# ══════════════════════════════════════════════════════════════════════════════
#
# IS = (P_exec - P_decision) × Q / (P_decision × Q)
#
# IS captura el costo TOTAL de implementar la estrategia vs el precio
# al momento de tomar la decisión. Es la suma de todos los costos:
#   IS ≈ slippage + comisiones + market impact + costo de oportunidad
#
# El costo de oportunidad surge cuando el precio se mueve ANTES de que
# podamos ejecutar la orden (especialmente relevante en momentum).
#
OPPORTUNITY_COST_BPS = 3.0  # estimación conservadora: 3 bps por rebalanceo

is_monthly = (slippage_monthly +
              commission_monthly +
              market_impact_monthly +
              (OPPORTUNITY_COST_BPS / 10000) * turnover_norm * 2)

print(f"\n📊 Implementation Shortfall total:")
print(f"   IS mensual medio:         {is_monthly.mean()*10000:.2f} bps")
print(f"   IS anualizado:            {is_monthly.mean()*12*10000:.0f} bps")
print(f"\n   Desglose del IS (anualizado):")
print(f"     Slippage:               {slippage_monthly.mean()*12*10000:.0f} bps")
print(f"     Comisiones:             {commission_monthly.mean()*12*10000:.0f} bps")
print(f"     Market impact:          {market_impact_monthly.mean()*12*10000:.0f} bps")
print(f"     Costo de oportunidad:   {OPPORTUNITY_COST_BPS*12:.0f} bps")

# ══════════════════════════════════════════════════════════════════════════════
# 8. P&L NETO — INTEGRANDO COSTOS EN EL BACKTESTER
# ══════════════════════════════════════════════════════════════════════════════
print("\n💹 Calculando P&L neto de costos...")

# Retorno bruto mensual del L/S (calculado en D2-D4)
ret_bruto = deciles_12_1["LS"].dropna()

# Alineamos los costos con los retornos
common_idx   = ret_bruto.index.intersection(is_monthly.index)
ret_bruto_al = ret_bruto.loc[common_idx]
is_al        = is_monthly.loc[common_idx].fillna(0)

# Retorno neto = retorno bruto - IS (los costos reducen el P&L)
ret_neto = ret_bruto_al - is_al

# ── Métricas comparativas ────────────────────────────────────────────────────
def annualized_return(r): return (1+r.dropna()).prod()**(12/len(r.dropna())) - 1
def sharpe(r, rf=0.02):
    rf_m = (1+rf)**(1/12)-1
    e = r.dropna()-rf_m
    return e.mean()/e.std()*np.sqrt(12)
def max_dd(r):
    c = (1+r.dropna()).cumprod()
    return ((c-c.cummax())/c.cummax()).min()
def calmar(r): return annualized_return(r)/abs(max_dd(r))

spy_monthly = spy_ret.resample("ME").apply(lambda x: (1+x).prod()-1)
spy_al = spy_monthly.loc[common_idx]

print("\n" + "="*60)
print(f"{'Métrica':<25} {'Bruto':>10} {'Neto':>10} {'SPY':>10}")
print("="*60)
metrics_pairs = [
    ("Ret. anual (%)",  lambda r: f"{annualized_return(r)*100:.2f}%"),
    ("Sharpe",          lambda r: f"{sharpe(r):.3f}"),
    ("Max DD (%)",      lambda r: f"{max_dd(r)*100:.2f}%"),
    ("Calmar",          lambda r: f"{calmar(r):.3f}"),
]
for metric_name, fn in metrics_pairs:
    print(f"  {metric_name:<23} {fn(ret_bruto_al):>10} "
          f"{fn(ret_neto):>10} {fn(spy_al):>10}")
print("="*60)

degradacion_sharpe = sharpe(ret_bruto_al) - sharpe(ret_neto)
print(f"\n  Degradación del Sharpe por costos: -{degradacion_sharpe:.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# 9. ANÁLISIS DE CAPACITY (AUM MÁXIMO)
# ══════════════════════════════════════════════════════════════════════════════
#
# La estrategia pierde rentabilidad a medida que el AUM crece,
# porque el market impact escala linealmente con el tamaño de las órdenes.
# El AUM de breakeven es donde el Sharpe neto cae a ~0.
#
print("\n🏦 Análisis de capacity (AUM máximo)...")

aum_range = np.logspace(6, 10, 30)  # de USD 1M a USD 10B
sharpes_netos = []

for aum_test in aum_range:
    scale_factor = aum_test / AUM
    mi_scaled    = market_impact_monthly * scale_factor
    is_scaled    = slippage_monthly + commission_monthly + mi_scaled + \
                   (OPPORTUNITY_COST_BPS / 10000) * turnover_norm * 2
    is_al_sc     = is_scaled.loc[common_idx].fillna(0)
    ret_neto_sc  = ret_bruto_al - is_al_sc
    sharpes_netos.append(sharpe(ret_neto_sc))

capacity_df = pd.DataFrame({
    "AUM_USD": aum_range,
    "Sharpe_neto": sharpes_netos
})

# AUM de breakeven (Sharpe = 0)
breakeven_idx = np.argmin(np.abs(capacity_df["Sharpe_neto"].values))
aum_breakeven = capacity_df["AUM_USD"].iloc[breakeven_idx]
print(f"   AUM de breakeven (Sharpe~0): USD {aum_breakeven/1e6:.0f}M")

# ══════════════════════════════════════════════════════════════════════════════
# 10. GUARDADO
# ══════════════════════════════════════════════════════════════════════════════
costs_df = pd.DataFrame({
    "slippage":      slippage_monthly,
    "commissions":   commission_monthly,
    "market_impact": market_impact_monthly,
    "IS_total":      is_monthly,
    "turnover":      turnover_norm,
    "ret_bruto":     ret_bruto,
    "ret_neto":      ret_neto,
}).dropna()

costs_df.to_parquet(f"{DATA_DIR}/execution_costs.parquet")
capacity_df.to_csv(f"{DATA_DIR}/capacity_analysis.csv", index=False)
print(f"\n💾 Datos guardados en /{DATA_DIR}/")

# ══════════════════════════════════════════════════════════════════════════════
# 11. VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
fig.suptitle("D6–D9: Execution Risk — Costos e Implementation Shortfall",
             fontsize=13, fontweight="bold")

# Plot 1: equity curve bruta vs neta vs SPY
ax = axes[0, 0]
cum_bruto = (1 + ret_bruto_al).cumprod()
cum_neto  = (1 + ret_neto).cumprod()
cum_spy   = (1 + spy_al.dropna()).cumprod()
ax.plot(cum_bruto.index, cum_bruto.values, label="L/S Bruto",
        color="steelblue", linewidth=1.3)
ax.plot(cum_neto.index,  cum_neto.values,  label="L/S Neto",
        color="crimson",   linewidth=1.3)
ax.plot(cum_spy.index,   cum_spy.values,   label="SPY",
        color="gray",      linewidth=1.0, linestyle="--")
ax.axhline(1, color="black", linewidth=0.5, linestyle=":")
ax.set_title("Equity curve: Bruto vs Neto vs SPY")
ax.set_ylabel("Retorno acumulado")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 2: desglose del IS mensual (stacked area)
ax = axes[0, 1]
idx = costs_df.index
ax.stackplot(idx,
             costs_df["slippage"]*10000,
             costs_df["commissions"]*10000,
             costs_df["market_impact"]*10000,
             labels=["Slippage", "Comisiones", "Market Impact"],
             colors=["#e74c3c", "#f39c12", "#8e44ad"],
             alpha=0.8)
ax.set_title("Desglose mensual del IS (bps)")
ax.set_ylabel("Costo (bps)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 3: turnover mensual
ax = axes[0, 2]
ax.bar(turnover_norm.index, turnover_norm.values * 100,
       width=20, color="steelblue", alpha=0.7, edgecolor="none")
ax.axhline(turnover_norm.mean()*100, color="red", linestyle="--",
           linewidth=1, label=f"Media: {turnover_norm.mean()*100:.1f}%")
ax.set_title("Turnover mensual del portfolio")
ax.set_ylabel("Turnover (%)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 4: spread Corwin-Schultz en el tiempo
ax = axes[1, 0]
spread_ts = spreads_monthly.median(axis=1) * 10000
ax.plot(spread_ts.index, spread_ts.values,
        color="darkorange", linewidth=1.0)
ax.fill_between(spread_ts.index, spread_ts.values, alpha=0.3, color="orange")
ax.set_title("Spread bid-ask estimado (mediana, bps)")
ax.set_ylabel("Spread (bps)")
ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Plot 5: capacity analysis
ax = axes[1, 1]
ax.semilogx(capacity_df["AUM_USD"]/1e6,
            capacity_df["Sharpe_neto"],
            color="steelblue", linewidth=2)
ax.axhline(0, color="red", linestyle="--", linewidth=1)
ax.axvline(aum_breakeven/1e6, color="orange", linestyle="--",
           linewidth=1.2, label=f"Breakeven: ${aum_breakeven/1e6:.0f}M")
ax.set_title("Análisis de Capacity: Sharpe neto vs AUM")
ax.set_xlabel("AUM (USD millones, escala log)")
ax.set_ylabel("Sharpe ratio neto")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Plot 6: comparación Sharpe por componente de costo
ax = axes[1, 2]
categorias = ["Bruto", "- Slippage", "- Comis.", "- MI", "= Neto"]
ret_sin_slip = ret_bruto_al - slippage_monthly.loc[common_idx].fillna(0)
ret_sin_com  = ret_sin_slip - commission_monthly.loc[common_idx].fillna(0)
ret_sin_mi   = ret_sin_com - market_impact_monthly.loc[common_idx].fillna(0)
sharpes_seq  = [
    sharpe(ret_bruto_al),
    sharpe(ret_sin_slip),
    sharpe(ret_sin_com),
    sharpe(ret_sin_mi),
    sharpe(ret_neto),
]
colors_bar = ["steelblue", "#e74c3c", "#f39c12", "#8e44ad", "crimson"]
bars = ax.bar(categorias, sharpes_seq, color=colors_bar, alpha=0.85, edgecolor="white")
ax.axhline(0, color="black", linewidth=0.8)
for bar, val in zip(bars, sharpes_seq):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{val:.2f}", ha="center", fontsize=8, fontweight="bold")
ax.set_title("Degradación del Sharpe por componente")
ax.set_ylabel("Sharpe ratio")
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(f"{DATA_DIR}/d6_execution_risk.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n📊 Gráfico guardado en data/d6_execution_risk.png")

# ══════════════════════════════════════════════════════════════════════════════
# RESUMEN FINAL
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("RESUMEN D6–D9: EXECUTION RISK")
print("="*60)
print(f"  AUM modelado:             USD {AUM/1e6:.0f}M")
print(f"  Turnover mensual medio:   {turnover_norm.mean()*100:.1f}%")
print(f"  IS anualizado total:      {is_monthly.mean()*12*10000:.0f} bps")
print(f"    - Slippage:             {slippage_monthly.mean()*12*10000:.0f} bps")
print(f"    - Comisiones:           {commission_monthly.mean()*12*10000:.0f} bps")
print(f"    - Market Impact:        {market_impact_monthly.mean()*12*10000:.0f} bps")
print(f"  Sharpe bruto:             {sharpe(ret_bruto_al):.3f}")
print(f"  Sharpe neto:              {sharpe(ret_neto):.3f}")
print(f"  AUM breakeven:            USD {aum_breakeven/1e6:.0f}M")
print("="*60)
print("\n✅ D6–D9 completo. Siguiente: D10–12 mitigaciones (TWAP + filtro turnover)")
