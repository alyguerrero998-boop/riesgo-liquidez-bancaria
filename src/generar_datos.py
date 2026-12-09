"""
Generador de saldos diarios de depositos de un banco mexicano ficticio.

Produce:
    data/saldos_diarios.csv          saldo diario por segmento (millones de MXN)
    data/supuestos_simulacion.json   parametros del simulador, activos liquidos
                                     y factores regulatorios usados en el analisis

Los datos son sinteticos. Cada segmento sigue un paseo aleatorio con deriva
(crecimiento) y recibe, durante cuatro episodios de estres, una salida adicional
de depositos proporcional a su sensibilidad. Con la misma semilla el archivo es
siempre identico.

Uso (desde la raiz del repositorio):
    python src/generar_datos.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"

SEMILLA = 20251231
FECHAS = pd.bdate_range("2022-01-03", "2025-12-31")

# mu: crecimiento anual; sigma: volatilidad diaria del log-saldo;
# kappa: salida diaria adicional (log-saldo) en el pico de un episodio de
# estres con severidad 1; basilea: factor de salida a 30 dias (Basilea III).
SEGMENTOS = {
    "Minorista estable":          dict(B0=40_000, mu=0.07, sigma=0.0015, kappa=0.0025, basilea=0.05),
    "Minorista no estable":       dict(B0=25_000, mu=0.06, sigma=0.0030, kappa=0.0050, basilea=0.10),
    "PyME":                       dict(B0=15_000, mu=0.07, sigma=0.0070, kappa=0.0090, basilea=0.10),
    "Corporativo no financiero":  dict(B0=20_000, mu=0.08, sigma=0.0120, kappa=0.0200, basilea=0.40),
    "Institucional y financiero": dict(B0=10_000, mu=0.08, sigma=0.0200, kappa=0.0600, basilea=1.00),
}

# Despues de cada episodio regresa una fraccion de lo retirado, repartida en 60 dias habiles
REBOTE_FRACCION = 0.95
REBOTE_DIAS = 60

# (inicio, dias habiles de duracion, severidad)
EPISODIOS = [
    ("2022-06-06", 22, 0.7),
    ("2023-03-13", 28, 1.3),
    ("2024-08-05", 20, 0.9),
    ("2025-05-12", 25, 1.1),
]

# Activos liquidos de alta calidad (millones de MXN, valor de mercado)
ACTIVOS_LIQUIDOS = {"Nivel 1": 25_500, "Nivel 2A": 6_000, "Nivel 2B": 1_500}
DESCUENTO_REGULATORIO = {"Nivel 1": 0.00, "Nivel 2A": 0.15, "Nivel 2B": 0.25}
DESCUENTO_BASE_ESTRES = {"Nivel 1": 0.003, "Nivel 2A": 0.03, "Nivel 2B": 0.08}
ENTRADAS_CONTRACTUALES = 6_000    # millones de MXN a 30 dias (cobros de cartera)
TOPE_ENTRADAS = 0.75              # las entradas computables no pasan de 75 % de las salidas


def forma_episodio(n_dias: int) -> np.ndarray:
    """Pulso triangular: sube hasta un tercio del episodio y luego baja a cero."""
    pico = max(1, n_dias // 3)
    sube = np.linspace(1 / pico, 1, pico)
    baja = np.linspace(1, 0, n_dias - pico, endpoint=False)
    return np.concatenate([sube, baja])


def generar() -> pd.DataFrame:
    rng = np.random.default_rng(SEMILLA)
    T = len(FECHAS)
    nombres = list(SEGMENTOS)

    # Efecto de aguinaldo en banca minorista: entrada en diciembre y reversion en enero
    mes = FECHAS.month.to_numpy()
    dia = FECHAS.day.to_numpy()
    aguinaldo = np.where((mes == 12) & (dia <= 20), 0.0025, 0.0)
    aguinaldo = aguinaldo - np.where((mes == 1) & (dia >= 5) & (dia <= 25), 0.0015, 0.0)

    estres = {s: np.zeros(T) for s in nombres}
    for inicio, n, sev in EPISODIOS:
        i0 = FECHAS.get_indexer([pd.Timestamp(inicio)], method="bfill")[0]
        w = forma_episodio(n)
        for s in nombres:
            sens = rng.lognormal(0.0, 0.2)       # cada segmento reacciona distinto en cada episodio
            salida = sev * sens * SEGMENTOS[s]["kappa"] * w[:T - i0]
            estres[s][i0:i0 + n] += salida
            i1 = i0 + n
            if i1 < T:
                tramo = estres[s][i1:i1 + REBOTE_DIAS]
                tramo -= REBOTE_FRACCION * salida.sum() / REBOTE_DIAS

    datos = {}
    for s, p in SEGMENTOS.items():
        ret = p["mu"] / 252 + p["sigma"] * rng.standard_normal(T)
        if s.startswith("Minorista"):
            ret = ret + aguinaldo
        logB = np.log(p["B0"]) + np.cumsum(ret - estres[s])
        datos[s] = np.exp(logB)
    df = pd.DataFrame(datos, index=FECHAS).round(2)
    df.index.name = "fecha"
    return df


def main() -> None:
    DIR_DATOS.mkdir(exist_ok=True)
    df = generar()
    df.to_csv(DIR_DATOS / "saldos_diarios.csv")
    sup = {
        "semilla": SEMILLA,
        "dias_habiles": len(df),
        "segmentos": SEGMENTOS,
        "rebote": dict(fraccion=REBOTE_FRACCION, dias_habiles=REBOTE_DIAS),
        "episodios_estres": [dict(inicio=i, dias_habiles=n, severidad=s) for i, n, s in EPISODIOS],
        "activos_liquidos_mdp": ACTIVOS_LIQUIDOS,
        "descuento_regulatorio": DESCUENTO_REGULATORIO,
        "descuento_base_estres": DESCUENTO_BASE_ESTRES,
        "entradas_contractuales_mdp": ENTRADAS_CONTRACTUALES,
        "tope_entradas": TOPE_ENTRADAS,
    }
    with open(DIR_DATOS / "supuestos_simulacion.json", "w", encoding="utf-8") as f:
        json.dump(sup, f, indent=2, ensure_ascii=False)
    fin = df.iloc[-1]
    print(f"Dias habiles: {len(df):,}  ({df.index[0].date()} a {df.index[-1].date()})")
    print("Saldos al cierre (millones de MXN):")
    print(fin.round(0).to_string())
    print(f"Total: {fin.sum():,.0f}")


if __name__ == "__main__":
    main()
