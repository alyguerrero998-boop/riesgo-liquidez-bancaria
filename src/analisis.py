"""
Riesgo de liquidez bancaria: salidas de depositos a 30 dias y razon de cobertura
de liquidez (LCR / CCL) bajo estres.

Etapas:
    1. Salida neta de depositos a 30 dias por segmento (ventanas moviles).
    2. Comparacion de las salidas observadas con los factores de Basilea III.
    3. Cópula gaussiana con marginales empiricas para simular salidas conjuntas,
       descuentos de liquidacion de los activos liquidos y distribucion del LCR.
    4. Validacion fuera de muestra (2025) y sensibilidad.
    5. Tamano del colchon de activos liquidos con restriccion de probabilidad
       y costo de acarreo.

Requiere haber corrido antes:  python src/generar_datos.py
Uso (desde la raiz del repositorio):  python src/analisis.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, rankdata

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
DIR_RES = RAIZ / "resultados"
DIR_RES.mkdir(exist_ok=True)

V = 21                       # dias habiles que equivalen a 30 dias naturales
FIN_CALIBRACION = pd.Timestamp("2024-12-31")
N_SIM = 200_000
N_BOOT = 500
SEMILLA = 7

# Supuestos del analisis (ver documento teorico, seccion 5)
GAMMA_ESTRES = 0.35          # sensibilidad del descuento de liquidacion al estres
TOPE_DESCUENTO = 0.60
DIFERENCIAL_ACARREO = 0.03   # costo anual de mantener activos liquidos en vez de cartera


def cargar():
    df = pd.read_csv(DIR_DATOS / "saldos_diarios.csv", index_col=0, parse_dates=True)
    with open(DIR_DATOS / "supuestos_simulacion.json", encoding="utf-8") as f:
        sup = json.load(f)
    return df, sup


def salidas_30d(B: np.ndarray) -> np.ndarray:
    """Fraccion del saldo que sale en los siguientes V dias habiles (salida neta)."""
    return np.maximum(0.0, 1.0 - B[V:] / B[:-V])


def bootstrap_bloques(O: np.ndarray, q: float, rng, bloque=V, n_boot=N_BOOT):
    n = O.shape[0]
    nb = int(np.ceil(n / bloque))
    qs = np.empty((n_boot, O.shape[1]))
    for b in range(n_boot):
        ini = rng.integers(0, n - bloque + 1, nb)
        idx = (ini[:, None] + np.arange(bloque)).ravel()[:n]
        qs[b] = np.quantile(O[idx], q, axis=0)
    return np.percentile(qs, [2.5, 97.5], axis=0)


def puntajes_normales(O: np.ndarray) -> np.ndarray:
    n = O.shape[0]
    Z = np.empty_like(O)
    for j in range(O.shape[1]):
        Z[:, j] = norm.ppf(rankdata(O[:, j], method="average") / (n + 1))
    return Z


def simular(O_cal, R, saldos, activos, sup, gamma, n=N_SIM, seed=SEMILLA, mult=1.0):
    """Simula salidas conjuntas, valor de liquidacion de los activos y LCR."""
    rng = np.random.default_rng(seed)
    k = O_cal.shape[1]
    L = np.linalg.cholesky(R + 1e-10 * np.eye(k))
    Z = rng.standard_normal((n, k)) @ L.T
    U = norm.cdf(Z)
    O = np.empty_like(U)
    for j in range(k):
        O[:, j] = np.quantile(O_cal[:, j], U[:, j])
    O = np.minimum(1.0, mult * O)                       # multiplicador de estres (1 = historico)
    A = O * saldos[None, :]
    salidas = A.sum(axis=1)
    entradas = np.minimum(sup["entradas_contractuales_mdp"], sup["tope_entradas"] * salidas)
    nco = salidas - entradas
    s = Z.mean(axis=1) / (np.sqrt(R.sum()) / k)           # factor de estres estandarizado
    estres = np.maximum(s, 0.0)
    hqla = np.zeros(n)
    for nivel, monto in activos.items():
        h = np.minimum(TOPE_DESCUENTO, sup["descuento_base_estres"][nivel] * np.exp(gamma * estres))
        hqla += monto * (1 - h)
    with np.errstate(divide="ignore"):
        lcr = hqla / nco
    return dict(O=O, salidas=salidas, nco=nco, hqla=hqla, lcr=lcr, s=s)


def es(x, q):
    corte = np.quantile(x, q)
    return float(x[x >= corte].mean())


def main() -> None:
    df, sup = cargar()
    rng = np.random.default_rng(SEMILLA)
    nombres = list(df.columns)
    basilea = np.array([sup["segmentos"][s]["basilea"] for s in nombres])
    activos = sup["activos_liquidos_mdp"]
    resumen = {}

    B = df.to_numpy()
    O = salidas_30d(B)
    f_ini = df.index[:-V]
    f_fin = df.index[V:]
    cal = (f_fin <= FIN_CALIBRACION)
    prueba = (f_ini >= pd.Timestamp("2025-01-01"))
    O_cal, O_te = O[cal], O[prueba]
    resumen["datos"] = {"dias_habiles": int(len(df)), "ventanas_calibracion": int(cal.sum()),
                        "ventanas_prueba": int(prueba.sum()), "ventana_dias_habiles": V,
                        "saldo_total_cierre": float(B[-1].sum()),
                        "saldos_cierre": {s: float(v) for s, v in zip(nombres, B[-1])}}

    # ---- 1. descriptivo ----
    desc = pd.DataFrame({
        "media": O_cal.mean(0), "p50": np.quantile(O_cal, .5, axis=0),
        "p95": np.quantile(O_cal, .95, axis=0), "p99": np.quantile(O_cal, .99, axis=0),
        "maximo": O_cal.max(0), "prop_con_salida": (O_cal > 0).mean(0)}, index=nombres)
    desc.round(4).to_csv(DIR_RES / "salidas_30d_descriptivo.csv")

    # ---- 2. salidas observadas frente a Basilea ----
    ic = bootstrap_bloques(O_cal, 0.99, rng)
    q99 = np.quantile(O_cal, 0.99, axis=0)
    exced_te = (O_te > q99[None, :]).mean(0)
    comp = pd.DataFrame({"segmento": nombres, "factor_basilea": basilea, "q99_calibracion": q99,
                         "q99_IC95_inf": ic[0], "q99_IC95_sup": ic[1],
                         "maximo_2025": O_te.max(0), "excedencias_2025": exced_te})
    comp.round(4).to_csv(DIR_RES / "salidas_vs_basilea.csv", index=False)
    resumen["salidas_vs_basilea"] = comp.round(4).to_dict(orient="records")

    # ---- LCR regulatorio (punto) ----
    saldos = B[-1]
    sal_b = float((saldos * basilea).sum())
    ent_b = min(sup["entradas_contractuales_mdp"], sup["tope_entradas"] * sal_b)
    nco_b = sal_b - ent_b
    hqla_b = sum(m * (1 - sup["descuento_regulatorio"][n]) for n, m in activos.items())
    lcr_b = hqla_b / nco_b
    hqla_nom = float(sum(activos.values()))
    resumen["basilea"] = {"salidas": sal_b, "entradas": ent_b, "nco": nco_b,
                          "hqla_ajustado": hqla_b, "hqla_nominal": hqla_nom, "lcr": lcr_b}

    # ---- 3. copula gaussiana y simulacion ----
    Z = puntajes_normales(O_cal)
    R = np.corrcoef(Z, rowvar=False)
    pd.DataFrame(R, index=nombres, columns=nombres).round(3).to_csv(DIR_RES / "correlacion_puntajes.csv")
    base = simular(O_cal, R, saldos, activos, sup, GAMMA_ESTRES)
    lcr, nco, hq = base["lcr"], base["nco"], base["hqla"]
    brecha = np.maximum(0.0, nco - hq)
    resumen["simulacion"] = {
        "n_sim": N_SIM, "prob_lcr_menor_100": float((lcr < 1).mean()),
        "lcr_mediana": float(np.median(lcr)), "lcr_p1": float(np.quantile(lcr, 0.01)),
        "lcr_p5": float(np.quantile(lcr, 0.05)),
        "nco_media": float(nco.mean()), "nco_var99": float(np.quantile(nco, 0.99)),
        "nco_es99": es(nco, 0.99), "nco_var999": float(np.quantile(nco, 0.999)),
        "brecha_media_si_hay": float(brecha[brecha > 0].mean()) if (brecha > 0).any() else 0.0,
        "salidas_var99": float(np.quantile(base["salidas"], 0.99)),
        "suma_comonotona_q99": float((q99 * saldos).sum()),
        "hqla_liquidacion_media": float(hq.mean()),
        "hqla_liquidacion_p1": float(np.quantile(hq, 0.01))}

    # ---- 4. validacion fuera de muestra ----
    w_cal = B[:-V][cal][-1]                   # estructura de saldos al fin de la calibracion
    sim_val = simular(O_cal, R, w_cal, activos, sup, GAMMA_ESTRES, seed=SEMILLA + 1)
    ratio_sim = sim_val["salidas"] / w_cal.sum()
    q99_tot = float(np.quantile(ratio_sim, 0.99))
    ratio_te = (O_te * B[:-V][prueba]).sum(1) / B[:-V][prueba].sum(1)
    resumen["validacion"] = {"q99_ratio_total_simulado": q99_tot,
                             "excedencias_2025_total": float((ratio_te > q99_tot).mean()),
                             "maximo_ratio_total_2025": float(ratio_te.max()),
                             "q95_ratio_total_simulado": float(np.quantile(ratio_sim, 0.95)),
                             "excedencias_2025_total_q95": float((ratio_te > np.quantile(ratio_sim, 0.95)).mean())}

    # ---- sensibilidad ----
    filas = []
    for lam in (0.0, 0.25, 0.5):
        Rl = (1 - lam) * R + lam * np.ones_like(R)
        np.fill_diagonal(Rl, 1.0)
        for gam in (GAMMA_ESTRES, 2 * GAMMA_ESTRES):
            r = simular(O_cal, Rl, saldos, activos, sup, gam, n=100_000, seed=SEMILLA + 2)
            filas.append({"mezcla_correlacion": lam, "gamma_descuento": gam,
                          "prob_lcr_menor_100": float((r["lcr"] < 1).mean()),
                          "lcr_p1": float(np.quantile(r["lcr"], 0.01)),
                          "nco_var99": float(np.quantile(r["nco"], 0.99)),
                          "nco_es99": es(r["nco"], 0.99)})
    sens = pd.DataFrame(filas)
    sens.round(4).to_csv(DIR_RES / "sensibilidad.csv", index=False)
    resumen["sensibilidad"] = sens.round(4).to_dict(orient="records")

    # ---- 5. estres inverso y colchon optimo ----
    k_b = nco_b / hqla_b
    mults = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    filas_inv = []
    for mu_ in mults:
        r = simular(O_cal, R, saldos, activos, sup, GAMMA_ESTRES, n=100_000, seed=SEMILLA + 3, mult=mu_)
        filas_inv.append({"multiplicador": mu_, "prob_lcr_menor_100": float((r["lcr"] < 1).mean()),
                          "lcr_p1": float(np.quantile(r["lcr"], 0.01)),
                          "nco_var99": float(np.quantile(r["nco"], 0.99))})
    inv = pd.DataFrame(filas_inv)
    inv.round(4).to_csv(DIR_RES / "estres_inverso.csv", index=False)
    resumen["estres_inverso"] = inv.round(4).to_dict(orient="records")
    # multiplicador con el que P(LCR < 100 %) llega a 1 %
    grilla = np.arange(1.0, 8.01, 0.25)
    pg = []
    for mu_ in grilla:
        r = simular(O_cal, R, saldos, activos, sup, GAMMA_ESTRES, n=60_000, seed=SEMILLA + 4, mult=mu_)
        pg.append(float((r["lcr"] < 1).mean()))
    pg = np.array(pg)
    m_star = float(grilla[np.argmax(pg >= 0.01)]) if (pg >= 0.01).any() else float("nan")
    resumen["estres_inverso_m1pct"] = m_star

    filas = []
    curvas = {}
    for mu_ in (1.0, 2.0, 3.0):
        r = simular(O_cal, R, saldos, activos, sup, GAMMA_ESTRES, seed=SEMILLA, mult=mu_)
        coc = r["nco"] / r["hqla"]
        curvas[mu_] = coc
        for alfa in (0.05, 0.01, 0.001):
            k = float(np.quantile(coc, 1 - alfa))
            H = k * hqla_nom
            filas.append({"multiplicador": mu_, "alfa": alfa, "factor_k": k, "colchon_mdp": H,
                          "dif_vs_actual_mdp": H - hqla_nom,
                          "costo_anual_mdp": DIFERENCIAL_ACARREO * H,
                          "dif_costo_vs_actual_mdp": DIFERENCIAL_ACARREO * (H - hqla_nom)})
    col = pd.DataFrame(filas)
    col.round(4).to_csv(DIR_RES / "colchon_optimo.csv", index=False)
    resumen["colchon"] = col.round(4).to_dict(orient="records")
    resumen["colchon_basilea"] = {"factor_k": k_b, "colchon_mdp": k_b * hqla_nom,
                                  "costo_anual_mdp": DIFERENCIAL_ACARREO * k_b * hqla_nom}
    resumen["colchon_actual"] = {"mdp": hqla_nom, "costo_anual_mdp": DIFERENCIAL_ACARREO * hqla_nom}
    resumen["supuestos"] = {"gamma_estres": GAMMA_ESTRES, "tope_descuento": TOPE_DESCUENTO,
                            "diferencial_acarreo": DIFERENCIAL_ACARREO,
                            "entradas_mdp": sup["entradas_contractuales_mdp"],
                            "tope_entradas": sup["tope_entradas"]}
    resumen["correlacion_media"] = float(R[np.triu_indices_from(R, 1)].mean())

    # ---- figuras ----
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    colores = ["#1f3a5f", "#2e7d32", "#ef6c00", "#6a1b9a", "#c62828"]
    # fig1
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for s, c in zip(nombres, colores):
        ax.plot(df.index, df[s] / df[s].iloc[0] * 100, lw=1.3, color=c, label=s)
    for e in sup["episodios_estres"]:
        i0 = df.index.get_indexer([pd.Timestamp(e["inicio"])], method="bfill")[0]
        ax.axvspan(df.index[i0], df.index[min(i0 + e["dias_habiles"], len(df) - 1)], color="gray", alpha=0.15)
    ax.set_ylabel("Saldo (índice, inicio = 100)")
    ax.set_title("Saldos diarios por segmento (zonas grises: episodios de estrés)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig1_saldos.png", dpi=160); plt.close(fig)
    # fig2
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    y = np.arange(len(nombres))[::-1]
    ax.errorbar(q99 * 100, y, xerr=[(q99 - ic[0]) * 100, (ic[1] - q99) * 100], fmt="o", color="#1f3a5f",
                capsize=3, label="Observado: cuantil 99 % (IC 95 %)")
    ax.plot(basilea * 100, y, "D", color="#c62828", label="Factor de Basilea III")
    ax.set_yticks(y); ax.set_yticklabels(nombres)
    ax.set_xlabel("Salida de depósitos a 30 días (% del saldo)")
    ax.set_title("Salidas observadas frente a los factores regulatorios")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig2_salidas_vs_basilea.png", dpi=160); plt.close(fig)
    # fig3
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    x = np.sort(nco)
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), color="#1f3a5f", lw=2)
    ax.axvline(hq.mean(), color="#2e7d32", ls="--", lw=1.3)
    ax.axvline(nco_b, color="#c62828", ls=":", lw=1.5)
    ax.axvline(np.quantile(nco, 0.99), color="gray", ls="-", lw=1)
    ax.text(hq.mean() * 0.99, 0.30, "activos líquidos\n(valor de liquidación medio)", color="#2e7d32", fontsize=8, ha="right")
    ax.text(nco_b * 0.99, 0.60, "salidas netas con\nfactores de Basilea", color="#c62828", fontsize=8, ha="right")
    ax.text(np.quantile(nco, 0.99) * 1.02, 0.80, "percentil 99", color="gray", fontsize=8)
    ax.set_xlabel("Salidas netas a 30 días simuladas (millones de MXN)")
    ax.set_ylabel("Probabilidad acumulada")
    ax.set_title("Salidas netas a 30 días frente a los activos líquidos")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig3_salidas_netas_simuladas.png", dpi=160); plt.close(fig)
    # fig4
    ks = np.linspace(0.1, 2.6, 200)
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for (mu_, coc), c in zip(curvas.items(), ["#1f3a5f", "#ef6c00", "#c62828"]):
        pr = np.array([(coc > k).mean() for k in ks]) * 100
        ax.plot(ks * hqla_nom, pr, color=c, lw=2, label=f"Salidas × {mu_:g} de las históricas")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axvline(hqla_nom, color="gray", lw=1)
    ax.text(hqla_nom * 1.01, 26, "colchón actual", fontsize=8, color="gray")
    ax.set_ylim(0, 30)
    ax.set_xlim(0, 60_000)
    ax.set_xlabel("Colchón de activos líquidos (millones de MXN)")
    ax.set_ylabel("Probabilidad de LCR < 100 % (%)")
    ax.set_title("Probabilidad de incumplir el LCR según el colchón")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(DIR_RES / "fig4_colchon.png", dpi=160); plt.close(fig)

    with open(DIR_RES / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False, default=float)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(desc.round(3).to_string()); print()
    print(comp.round(3).to_string(index=False)); print()
    print("Basilea:", {k: round(v, 3) for k, v in resumen["basilea"].items()})
    print("Simulación:", {k: round(v, 3) for k, v in resumen["simulacion"].items()})
    print("Validación:", {k: round(v, 4) for k, v in resumen["validacion"].items()})
    print(inv.round(3).to_string(index=False)); print("m* (P=1%):", m_star)
    print(col.round(3).to_string(index=False)); print(sens.round(3).to_string(index=False))
    print("corr media:", round(resumen["correlacion_media"], 3))


if __name__ == "__main__":
    main()
