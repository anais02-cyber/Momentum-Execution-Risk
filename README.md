# Backtesting Momentum con Análisis de Execution Risk

**Proyecto Final — Finanzas Cuantitativas**  
Grupo 4 · Abril 2024

---

## Descripción

Sistema de backtesting para estrategias de momentum de renta variable en el universo del S&P 500 (2010–2023), con un módulo completo de modelado de costos de ejecución. El proyecto cuantifica la degradación del Sharpe ratio al pasar de performance bruta a neta, estima el AUM máximo viable (capacity), y evalúa estrategias de mitigación (TWAP y filtro de señal).

### Señales implementadas
- **MOM_12_1**: Momentum clásico (Jegadeesh & Titman, 1993) — retorno 12 meses excluyendo el mes inmediato anterior
- **MOM_1**: Momentum de corto plazo — retorno del último mes
- **MOM_REV**: Reversión de corto plazo — señal contrarian

### Modelo de costos
- Slippage estimado con Corwin-Schultz (2012) a partir de precios High-Low
- Comisiones fijas de 5 bps por lado
- Market impact lineal: `MI = η × (Q/ADV) × σ` (Almgren-Chriss)
- Implementation Shortfall completo (Perold, 1988)

---

## Estructura del repositorio

```
momentum-execution-risk/
│
├── README.md                  ← este archivo
├── requirements.txt           ← dependencias
├── run_all.py                 ← ejecuta el pipeline completo
│
├── 01_datos_universo.py       ← E1: descarga y limpieza de datos S&P 500
├── 02_señales_momentum.py     ← E1: construcción de señales y backtesting bruto
├── 03_execution_risk.py       ← E2: slippage, market impact, IS, capacity
├── 04_mitigaciones.py         ← E2: TWAP vs instantáneo, filtro de señal
│
├── data/                      ← generado automáticamente al correr el pipeline
│   ├── prices.parquet
│   ├── returns.parquet
│   ├── spy_returns.parquet
│   ├── prices_high.parquet
│   ├── prices_low.parquet
│   ├── prices_volume.parquet
│   ├── deciles_mom1201.parquet
│   ├── deciles_mom1.parquet
│   ├── deciles_momrev.parquet
│   ├── execution_costs.parquet
│   ├── mitigaciones.parquet
│   ├── metrics_bruto.csv
│   ├── capacity_analysis.csv
│   ├── summary_mitigaciones.csv
│   ├── filtro_theta_sweep.csv
│   ├── d1_exploracion.png
│   ├── d2_señales_momentum.png
│   ├── d6_execution_risk.png
│   └── d10_mitigaciones.png
│
└── informe/
    └── informe_momentum.docx  ← E3: informe técnico
```

---

## Instalación

### Requisitos previos
- Python 3.10 o superior
- pip

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/momentum-execution-risk.git
cd momentum-execution-risk

# 2. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Instalar dependencias
pip install -r requirements.txt
```

---

## Ejecución

### Pipeline completo (un solo comando)

```bash
python run_all.py
```

Esto ejecuta los 4 módulos en orden, genera todos los archivos en `data/` y muestra un resumen final con las métricas clave.

### Ejecución modular (paso a paso)

```bash
python 01_datos_universo.py       # ~3-5 min (descarga de datos)
python 02_señales_momentum.py     # ~1 min
python 03_execution_risk.py       # ~5-10 min (descarga High/Low y Volume)
python 04_mitigaciones.py         # ~2-3 min
```

> **Nota**: La primera ejecución descarga datos de yfinance (~500 tickers, 14 años). Las ejecuciones siguientes usan la caché en `data/` y son mucho más rápidas.

---

## Outputs principales

| Archivo | Descripción |
|---|---|
| `data/metrics_bruto.csv` | Sharpe, retorno anual, max DD y Calmar de las 3 señales + SPY |
| `data/capacity_analysis.csv` | Sharpe neto vs AUM (de USD 1M a USD 10B) |
| `data/summary_mitigaciones.csv` | Comparación bruto / instantáneo / TWAP / TWAP+filtro |
| `data/d2_señales_momentum.png` | Equity curves por decil + crashes momentum |
| `data/d6_execution_risk.png` | Desglose IS, capacity, degradación del Sharpe |
| `data/d10_mitigaciones.png` | Trade-off señal vs costo, θ óptimo |

---

## Decisiones metodológicas clave

### Survivorship bias
Se usa la composición actual del S&P 500 (fuente: Wikipedia), lo que excluye empresas removidas entre 2010 y 2023. Este sesgo sobreestima los retornos brutos en ~1-3% anual. Se documenta como limitación explícita dado que Bloomberg (con composición histórica) no está disponible.

### Look-ahead bias
Todas las señales se calculan con información disponible al **fin del mes t**. El portfolio se forma al **inicio del mes t+1**. Implementado mediante `shift(1)` sobre retornos mensuales. El skip-month de MOM_12_1 excluye el mes inmediato anterior para evitar capturar reversión de corto plazo.

### Spread bid-ask sin Bloomberg
Se utiliza el estimador Corwin-Schultz (2012), que aproxima el spread efectivo a partir de precios High-Low diarios. Es la alternativa estándar en la literatura cuando no se dispone de datos TAQ o Bloomberg BID/ASK.

### Parámetros del modelo de costos
| Parámetro | Valor | Justificación |
|---|---|---|
| Comisión | 5 bps/lado | Estimación conservadora para institucional |
| Slippage factor | 50% del spread | Half-spread estándar en literatura |
| η (market impact) | 0.1 | Calibrado empíricamente (Almgren & Chriss) |
| AUM base | USD 100M | Tamaño típico de fondo cuantitativo pequeño |

---

## Referencias

- Almgren, R. & Chriss, N. (2001). Optimal Execution of Portfolio Transactions. *Journal of Risk*, 3(2), 5–39.
- Corwin, S. & Schultz, P. (2012). A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices. *Journal of Finance*, 67(2), 719–760.
- Daniel, K. & Moskowitz, T. (2016). Momentum Crashes. *Journal of Financial Economics*, 122(2), 221–247.
- Jegadeesh, N. & Titman, S. (1993). Returns to Buying Winners and Selling Losers. *Journal of Finance*, 48(1), 65–91.
- Perold, A. (1988). The Implementation Shortfall: Paper versus Reality. *Journal of Portfolio Management*, 14(3), 4–9.

---

## Autores

| Integrante | Módulo principal |
|---|---|
| Integrante 1 | E1 — Datos y señales (01, 02) |
| Integrante 2 | E2 — Execution risk (03) |
| Integrante 3 | E2 — Mitigaciones (04) |
| Integrante 4 | E3 — Informe y análisis |
