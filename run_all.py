"""
run_all.py — Pipeline completo de backtesting momentum + execution risk
=======================================================================
Ejecuta los 4 módulos en orden y muestra un resumen final.

Uso:
    python run_all.py              # pipeline completo
    python run_all.py --from 3    # desde el módulo 3 (usa caché de 1 y 2)
    python run_all.py --only 2    # solo el módulo 2

Tiempo estimado primera ejecución: 15-25 minutos (descarga de datos)
Tiempo estimado con caché:          5-8 minutos
"""

import subprocess
import sys
import time
import os
import argparse
import pandas as pd

# ── Configuración ─────────────────────────────────────────────────────────────
MODULES = [
    {
        "id":     1,
        "script": "01_datos_universo.py",
        "name":   "Datos y universo S&P 500",
        "desc":   "Descarga precios ajustados 2010–2023 (~500 tickers)",
        "output": "data/prices.parquet",
    },
    {
        "id":     2,
        "script": "02_señales_momentum.py",
        "name":   "Señales momentum y backtesting bruto",
        "desc":   "MOM_12_1, MOM_1, MOM_REV · portfolios por deciles",
        "output": "data/deciles_mom1201.parquet",
    },
    {
        "id":     3,
        "script": "03_execution_risk.py",
        "name":   "Módulo de execution risk",
        "desc":   "Slippage (CS), comisiones, market impact, IS, capacity",
        "output": "data/execution_costs.parquet",
    },
    {
        "id":     4,
        "script": "04_mitigaciones.py",
        "name":   "Mitigaciones",
        "desc":   "TWAP 3 días vs instantáneo · filtro de señal θ",
        "output": "data/mitigaciones.parquet",
    },
]

# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt_time(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds//60:.0f}m {seconds%60:.0f}s"

def print_header():
    print("\n" + "="*65)
    print("  BACKTESTING MOMENTUM CON EXECUTION RISK")
    print("  Pipeline completo — Proyecto Final Finanzas Cuantitativas")
    print("="*65)

def print_step(module, status, elapsed=None):
    icons = {"running": "⏳", "ok": "✅", "skip": "⏭ ", "error": "❌"}
    icon = icons.get(status, "  ")
    base = f"  {icon} [{module['id']}/4] {module['name']}"
    if elapsed:
        print(f"{base:<55} {fmt_time(elapsed):>6}")
    else:
        print(base)

def run_module(module):
    """Ejecuta un módulo y retorna (éxito, tiempo_segundos)."""
    start = time.time()
    result = subprocess.run(
        [sys.executable, module["script"]],
        capture_output=False,
        text=True,
    )
    elapsed = time.time() - start
    return result.returncode == 0, elapsed

def check_cached(module):
    """True si el output del módulo ya existe en disco."""
    return os.path.exists(module["output"])

# ── Resumen final ─────────────────────────────────────────────────────────────
def print_summary():
    print("\n" + "="*65)
    print("  RESULTADOS FINALES")
    print("="*65)

    # Métricas brutas
    try:
        metrics = pd.read_csv("data/metrics_bruto.csv", index_col=0)
        print("\n  Performance bruta (sin costos):")
        print(f"  {'Estrategia':<30} {'Ret.A.':>8} {'Sharpe':>8} {'MaxDD':>8}")
        print("  " + "-"*56)
        for idx, row in metrics.iterrows():
            ret  = f"{row.get('Ret. Anual (%)', row.get('Ret. anual (%)', '?')):.2f}%"
            sh   = f"{row.get('Sharpe', '?'):.3f}"
            dd   = f"{row.get('Max DD (%)', '?'):.2f}%"
            print(f"  {idx:<30} {ret:>8} {sh:>8} {dd:>8}")
    except Exception as e:
        print(f"  [No se pudo leer metrics_bruto.csv: {e}]")

    # Resumen mitigaciones
    try:
        summary = pd.read_csv("data/summary_mitigaciones.csv", index_col=0)
        print("\n  Comparación bruto vs neto (MOM_12_1 L/S):")
        print(f"  {'Estrategia':<35} {'Sharpe':>8} {'Ret.A.':>8}")
        print("  " + "-"*53)
        for idx, row in summary.iterrows():
            sh  = f"{row.get('Sharpe', '?'):.3f}"
            ret = f"{row.get('Ret. Anual', '?'):.2f}%"
            print(f"  {idx:<35} {sh:>8} {ret:>8}")
    except Exception as e:
        print(f"  [No se pudo leer summary_mitigaciones.csv: {e}]")

    # AUM breakeven
    try:
        cap = pd.read_csv("data/capacity_analysis.csv")
        breakeven_row = cap.iloc[(cap["Sharpe_neto"].abs()).argmin()]
        aum_be = breakeven_row["AUM_USD"]
        print(f"\n  AUM breakeven (Sharpe neto ≈ 0): USD {aum_be/1e6:.0f}M")
    except Exception as e:
        print(f"  [No se pudo leer capacity_analysis.csv: {e}]")

    # Archivos generados
    print("\n  Archivos generados en data/:")
    outputs = [
        "data/metrics_bruto.csv",
        "data/capacity_analysis.csv",
        "data/summary_mitigaciones.csv",
        "data/d2_señales_momentum.png",
        "data/d6_execution_risk.png",
        "data/d10_mitigaciones.png",
    ]
    for f in outputs:
        exists = "✅" if os.path.exists(f) else "❌"
        size   = f"({os.path.getsize(f)//1024} KB)" if os.path.exists(f) else ""
        print(f"    {exists} {f:<45} {size}")

    print("\n" + "="*65)
    print("  Pipeline completado. Revisar data/ para todos los outputs.")
    print("="*65 + "\n")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Pipeline completo de backtesting momentum + execution risk"
    )
    parser.add_argument(
        "--from", dest="from_module", type=int, default=1,
        help="Ejecutar desde el módulo N (usa caché de módulos anteriores)"
    )
    parser.add_argument(
        "--only", dest="only_module", type=int, default=None,
        help="Ejecutar solo el módulo N"
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Ignorar caché y reejecutar todo desde cero"
    )
    args = parser.parse_args()

    print_header()
    print(f"\n  Python: {sys.version.split()[0]}")
    print(f"  Directorio: {os.getcwd()}")

    # Verificar que los scripts existen
    missing = [m["script"] for m in MODULES if not os.path.exists(m["script"])]
    if missing:
        print(f"\n❌ Scripts faltantes: {', '.join(missing)}")
        print("   Asegúrate de ejecutar desde el directorio raíz del repositorio.")
        sys.exit(1)

    print("\n  Módulos a ejecutar:")
    total_start = time.time()
    results = []

    for module in MODULES:
        # Filtros de módulo
        if args.only_module and module["id"] != args.only_module:
            continue
        if not args.only_module and module["id"] < args.from_module:
            continue

        # Verificar caché
        if not args.no_cache and check_cached(module):
            cached_msg = f"  ⏭  [{module['id']}/4] {module['name']} (caché disponible, saltando)"
            print(cached_msg)
            results.append((module, "skip", 0))
            continue

        # Ejecutar
        print(f"\n  ⏳ [{module['id']}/4] {module['name']}")
        print(f"     {module['desc']}")
        print()

        success, elapsed = run_module(module)

        if success:
            print_step(module, "ok", elapsed)
            results.append((module, "ok", elapsed))
        else:
            print_step(module, "error", elapsed)
            print(f"\n❌ Error en módulo {module['id']}. Abortando pipeline.")
            print("   Revisa el output de error arriba para más detalles.")
            sys.exit(1)

    total_elapsed = time.time() - total_start

    # Si se ejecutó todo, mostrar resumen
    if not args.only_module:
        print_summary()

    print(f"  Tiempo total: {fmt_time(total_elapsed)}")

    # Módulos saltados por caché
    skipped = [m for m, s, _ in results if s == "skip"]
    if skipped:
        print(f"  Módulos con caché (no reejecutados): {[m['id'] for m in skipped]}")
        print("  → Usa --no-cache para forzar reejecución completa")

    print()

if __name__ == "__main__":
    main()
