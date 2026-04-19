"""
PROYECTO 1 — Backtesting Momentum con Execution Risk
D1–2: Adquisición y preparación de datos
======================================================
Fuente: yfinance (precios ajustados diarios)
Universo: S&P 500, período 2010–2023
Nota survivorship bias: documentada explícitamente (ver abajo)
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os

warnings.filterwarnings("ignore")

# ── Configuración general ────────────────────────────────────────────────────
START = "2010-01-01"
END   = "2023-12-31"
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# ── 1. UNIVERSO: componentes actuales del S&P 500 ───────────────────────────
# Scrapeamos la lista actual de Wikipedia (504 tickers aprox.)
# NOTA SURVIVORSHIP BIAS: esta lista solo contiene empresas que
# SOBREVIVIERON hasta hoy. Empresas que quebraron o fueron removidas
# del índice entre 2010–2023 no están incluidas. Esto sesga los
# retornos al alza. Lo documentamos y lo aceptamos como limitación.

def get_sp500_tickers() -> list[str]:
    """Descarga la lista actual de tickers del S&P 500 desde Wikipedia."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    tables = pd.read_html(url)
    df = tables[0]
    tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
    return tickers

print("📥 Obteniendo lista de tickers del S&P 500...")
tickers = get_sp500_tickers()
print(f"   → {len(tickers)} tickers encontrados")

# ── 2. DESCARGA DE PRECIOS AJUSTADOS ────────────────────────────────────────
# Usamos 'Adj Close' para incorporar dividendos y splits automáticamente.
# yfinance ajusta hacia atrás, lo que es correcto para backtesting.

print(f"\n📡 Descargando precios ajustados ({START} → {END})...")
print("   (puede tardar 2–3 minutos)")

raw = yf.download(
    tickers,
    start=START,
    end=END,
    auto_adjust=True,   # retorna precios ya ajustados
    progress=True,
    threads=True,
)

# Extraemos solo el precio de cierre ajustado
prices = raw["Close"].copy()

print(f"\n✅ Descarga completa")
print(f"   Forma del DataFrame: {prices.shape}")
print(f"   Período: {prices.index[0].date()} → {prices.index[-1].date()}")

# ── 3. LIMPIEZA DE DATOS ─────────────────────────────────────────────────────

# 3a. Eliminar columnas con demasiados NaN (acciones con historia corta)
threshold = 0.30  # máximo 30% de días sin datos
missing_pct = prices.isna().mean()
tickers_ok = missing_pct[missing_pct < threshold].index.tolist()
prices = prices[tickers_ok]
print(f"\n🧹 Filtro de datos faltantes (umbral {threshold*100:.0f}%):")
print(f"   Tickers retenidos: {len(tickers_ok)} / {len(tickers)}")

# 3b. Forward-fill hasta 5 días (fines de semana, feriados locales)
prices = prices.ffill(limit=5)

# 3c. Eliminar filas donde TODOS los tickers son NaN (feriados globales)
prices = prices.dropna(how="all")

# 3d. Reporte de NaN residuales
nan_residual = prices.isna().sum().sum()
print(f"   NaN residuales tras ffill: {nan_residual:,}")

# ── 4. CÁLCULO DE RETORNOS DIARIOS ──────────────────────────────────────────
returns = prices.pct_change()

# Winsorizar retornos extremos (±50%) para eliminar errores de datos
returns = returns.clip(lower=-0.50, upper=0.50)

# Eliminar primer día (NaN por pct_change)
returns = returns.iloc[1:]

print(f"\n📊 Retornos diarios calculados")
print(f"   Shape: {returns.shape}")
print(f"   Retorno medio diario (cross-sectional): {returns.mean().mean()*100:.4f}%")
print(f"   Volatilidad media diaria: {returns.std().mean()*100:.2f}%")

# ── 5. BENCHMARK: SPY ───────────────────────────────────────────────────────
print("\n📡 Descargando SPY como benchmark...")
spy_raw = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)
spy_returns = spy_raw["Close"].pct_change().dropna()
spy_returns.name = "SPY"

# ── 6. GUARDADO ─────────────────────────────────────────────────────────────
prices.to_parquet(f"{DATA_DIR}/prices.parquet")
returns.to_parquet(f"{DATA_DIR}/returns.parquet")
spy_returns.to_frame().to_parquet(f"{DATA_DIR}/spy_returns.parquet")

print(f"\n💾 Archivos guardados en /{DATA_DIR}/")
print(f"   prices.parquet   → precios ajustados")
print(f"   returns.parquet  → retornos diarios")
print(f"   spy_returns.parquet → benchmark SPY")

# ── 7. VISUALIZACIÓN ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("D1–D2: Exploración del universo S&P 500 (2010–2023)", fontsize=14, fontweight="bold")

# Plot 1: número de tickers con datos por fecha
n_valid = prices.notna().sum(axis=1)
axes[0, 0].plot(n_valid.index, n_valid.values, linewidth=0.8, color="steelblue")
axes[0, 0].set_title("Tickers con datos por fecha")
axes[0, 0].set_ylabel("N° de tickers")
axes[0, 0].axhline(n_valid.mean(), color="red", linestyle="--", linewidth=1, label=f"Media: {n_valid.mean():.0f}")
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Plot 2: distribución de retornos diarios (cross-sectional)
all_rets = returns.values.flatten()
all_rets = all_rets[~np.isnan(all_rets)]
axes[0, 1].hist(all_rets * 100, bins=200, color="steelblue", alpha=0.7, edgecolor="none")
axes[0, 1].set_title("Distribución de retornos diarios")
axes[0, 1].set_xlabel("Retorno diario (%)")
axes[0, 1].set_ylabel("Frecuencia")
axes[0, 1].axvline(0, color="red", linewidth=1)
axes[0, 1].set_xlim(-15, 15)
axes[0, 1].grid(alpha=0.3)

# Plot 3: SPY buy & hold
spy_cum = (1 + spy_returns).cumprod()
axes[1, 0].plot(spy_cum.index, spy_cum.values, color="darkorange", linewidth=1.2)
axes[1, 0].set_title("SPY — Benchmark buy & hold")
axes[1, 0].set_ylabel("Retorno acumulado")
axes[1, 0].axhline(1, color="gray", linestyle="--", linewidth=0.8)
axes[1, 0].grid(alpha=0.3)
axes[1, 0].fill_between(spy_cum.index, 1, spy_cum.values,
                         where=(spy_cum.values >= 1), alpha=0.15, color="green")
axes[1, 0].fill_between(spy_cum.index, 1, spy_cum.values,
                         where=(spy_cum.values < 1), alpha=0.15, color="red")

# Plot 4: volatilidad rolling 60d del mercado (mediana cross-sectional)
vol_60 = returns.rolling(60).std().median(axis=1) * np.sqrt(252)
axes[1, 1].plot(vol_60.index, vol_60.values * 100, color="purple", linewidth=0.9)
axes[1, 1].set_title("Volatilidad anualizada mediana (rolling 60d)")
axes[1, 1].set_ylabel("Volatilidad (%)")
axes[1, 1].grid(alpha=0.3)
# Marcar crisis
for fecha, label in [("2020-03-15", "COVID"), ("2022-01-01", "Rate hikes")]:
    axes[1, 1].axvline(pd.Timestamp(fecha), color="red", linestyle="--",
                        linewidth=1, alpha=0.7)
    axes[1, 1].text(pd.Timestamp(fecha), vol_60.max()*100*0.85,
                     label, fontsize=8, color="red", rotation=90)

plt.tight_layout()
plt.savefig(f"{DATA_DIR}/d1_exploracion.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n📊 Gráfico guardado en data/d1_exploracion.png")

# ── 8. RESUMEN FINAL ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("RESUMEN D1–D2")
print("="*55)
print(f"  Período:              {START} → {END}")
print(f"  Tickers finales:      {len(tickers_ok)}")
print(f"  Días de trading:      {len(prices)}")
print(f"  Obs. totales:         {prices.notna().sum().sum():,}")
print(f"  Survivorship bias:    DOCUMENTADO (lista actual Wikipedia)")
print(f"  Ajuste corporativo:   Automático (yfinance auto_adjust=True)")
print(f"  Benchmark:            SPY")
print("="*55)
print("\n✅ D1–D2 completo. Siguiente paso: D2–4 señales momentum")
