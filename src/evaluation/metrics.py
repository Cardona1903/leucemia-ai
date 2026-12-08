"""Evaluación clínica para la clasificación binaria ALL (1) vs. Hem (0).

Regla del proyecto: **el accuracy nunca se reporta solo**. Con un desbalance
de 2,1:1, un modelo que prediga siempre ALL acierta ~68 % sin haber aprendido
nada. Lo que importa en un problema médico es la sensibilidad (no dejar pasar
un caso de leucemia) y el AUC (capacidad de ordenar casos, independiente del
umbral).

Convención de la matriz de confusión de scikit-learn con labels=[0, 1]:

        [[VN, FP],
         [FN, VP]]

donde la clase positiva es ALL. Un **falso negativo** es un paciente con
leucemia clasificado como sano: el error más grave de los dos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

ORDEN_COLUMNAS = [
    "sensibilidad", "especificidad", "precision_vpp", "vpn",
    "f1", "roc_auc", "pr_auc", "accuracy", "umbral",
    "VP", "FN", "VN", "FP",
]


def elegir_umbral(
    y_val: np.ndarray,
    p_val: np.ndarray,
    criterio: str = "f1",
    sensibilidad_minima: float = 0.90,
) -> float:
    """Elige el umbral de decisión USANDO SOLO VALIDACIÓN.

    El 0,5 por defecto casi nunca es el mejor umbral con clases
    desbalanceadas. Elegirlo mirando el test sería hacer trampa, así que se
    elige aquí y luego se aplica tal cual al test.

    Criterios
    ---------
    "f1"        : maximiza el F1 (equilibrio precisión/sensibilidad).
    "youden"    : maximiza sensibilidad + especificidad - 1 (índice J).
    "sens_min"  : el umbral más alto que todavía garantiza
                  sensibilidad >= `sensibilidad_minima`. Es el criterio más
                  defendible en cribado médico: se fija el nivel de casos que
                  no se quieren dejar pasar y se acepta el costo en falsas
                  alarmas.
    """
    y_val = np.asarray(y_val).astype(int).ravel()
    p_val = np.asarray(p_val, dtype=float).ravel()
    rejilla = np.unique(np.round(np.linspace(0.01, 0.99, 99), 4))

    if criterio == "f1":
        puntajes = [f1_score(y_val, (p_val >= u).astype(int), zero_division=0) for u in rejilla]
        return float(rejilla[int(np.argmax(puntajes))])

    if criterio == "youden":
        fpr, tpr, umbrales = roc_curve(y_val, p_val)
        j = tpr - fpr
        return float(umbrales[int(np.argmax(j))])

    if criterio == "sens_min":
        mejor = None
        for u in rejilla:
            pred = (p_val >= u).astype(int)
            vp = int(((pred == 1) & (y_val == 1)).sum())
            fn = int(((pred == 0) & (y_val == 1)).sum())
            sens = vp / (vp + fn) if (vp + fn) else 0.0
            if sens >= sensibilidad_minima:
                mejor = float(u)  # la rejilla sube, así que queda el más alto
        if mejor is None:
            print(f"ADVERTENCIA: ningún umbral alcanza sensibilidad "
                  f">= {sensibilidad_minima}; se usa 0.5.")
            return 0.5
        return mejor

    raise ValueError(f"Criterio no reconocido: '{criterio}'")


def evaluar(y_true, p_prob, umbral: float = 0.5, nombre: str = "modelo") -> dict:
    """Calcula el conjunto completo de métricas para un modelo ya entrenado.

    `p_prob` son las probabilidades predichas de la clase ALL, no las
    etiquetas: el ROC-AUC y el PR-AUC se calculan sobre las probabilidades
    (son independientes del umbral), y el resto sobre las predicciones
    binarizadas con `umbral`.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    p_prob = np.asarray(p_prob, dtype=float).ravel()
    pred = (p_prob >= umbral).astype(int)

    vn, fp, fn, vp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    sensibilidad = vp / (vp + fn) if (vp + fn) else 0.0
    especificidad = vn / (vn + fp) if (vn + fp) else 0.0
    vpp = vp / (vp + fp) if (vp + fp) else 0.0
    vpn = vn / (vn + fn) if (vn + fn) else 0.0
    f1 = 2 * vpp * sensibilidad / (vpp + sensibilidad) if (vpp + sensibilidad) else 0.0

    # Si el conjunto trae una sola clase, el AUC no está definido.
    if len(np.unique(y_true)) < 2:
        roc, pr = float("nan"), float("nan")
        print(f"ADVERTENCIA [{nombre}]: el conjunto tiene una sola clase; "
              "ROC-AUC y PR-AUC quedan como NaN.")
    else:
        roc = roc_auc_score(y_true, p_prob)
        pr = average_precision_score(y_true, p_prob)

    return {
        "modelo": nombre,
        "sensibilidad": sensibilidad,
        "especificidad": especificidad,
        "precision_vpp": vpp,
        "vpn": vpn,
        "f1": f1,
        "roc_auc": roc,
        "pr_auc": pr,
        "accuracy": (vp + vn) / len(y_true),
        "umbral": umbral,
        "VP": int(vp), "FN": int(fn), "VN": int(vn), "FP": int(fp),
    }


def imprimir_resultado(r: dict) -> None:
    """Imprime un resultado en formato legible, con la lectura clínica."""
    print(f"\n{'='*58}\n{r['modelo']}\n{'='*58}")
    print(f"  ROC-AUC        : {r['roc_auc']:.4f}")
    print(f"  PR-AUC         : {r['pr_auc']:.4f}")
    print(f"  Sensibilidad   : {r['sensibilidad']:.4f}   (ALL detectada)")
    print(f"  Especificidad  : {r['especificidad']:.4f}   (Hem bien clasificada)")
    print(f"  Precisión (VPP): {r['precision_vpp']:.4f}")
    print(f"  VPN            : {r['vpn']:.4f}")
    print(f"  F1             : {r['f1']:.4f}")
    print(f"  Accuracy       : {r['accuracy']:.4f}   (referencia, no concluir con esto)")
    print(f"  Umbral         : {r['umbral']:.2f}")
    print(f"\n  Matriz de confusión        pred Hem   pred ALL")
    print(f"    real Hem (negativo)        {r['VN']:>8}   {r['FP']:>8}")
    print(f"    real ALL (positivo)        {r['FN']:>8}   {r['VP']:>8}")
    print(f"\n  {r['FN']} falsos negativos: pacientes con leucemia clasificados como sanos.")


def tabla_comparativa(resultados: list[dict], ordenar_por: str = "roc_auc") -> pd.DataFrame:
    """Arma la tabla comparativa entre modelos, lista para el paper."""
    df = pd.DataFrame(resultados).set_index("modelo")
    columnas = [c for c in ORDEN_COLUMNAS if c in df.columns]
    df = df[columnas]
    if ordenar_por in df.columns:
        df = df.sort_values(ordenar_por, ascending=False)
    return df.round(4)


def efecto_fuga(estricto: dict, aleatorio: dict) -> dict:
    """Cuantifica cuánto INFLA las métricas una partición a nivel de imagen
    frente a una partición disjunta por paciente.

    Es el resultado central del proyecto: la diferencia entre lo que un
    modelo parece valer y lo que vale cuando se lo evalúa sobre pacientes
    que nunca vio.
    """
    metricas = ["roc_auc", "pr_auc", "sensibilidad", "especificidad", "f1", "accuracy"]
    filas = []
    for m in metricas:
        filas.append({
            "métrica": m,
            "split aleatorio (por imagen)": round(aleatorio[m], 4),
            "split disjunto (por paciente)": round(estricto[m], 4),
            "inflación": round(aleatorio[m] - estricto[m], 4),
        })
    return pd.DataFrame(filas).set_index("métrica")


# ---------------------------------------------------------------- gráficas

def graficar_curvas(historias: dict, metrica: str = "auc", titulo: str | None = None):
    """Curvas de aprendizaje (train vs. validación) para uno o varios modelos.

    Lo que hay que mirar: si la curva de validación se separa de la de train
    y empieza a empeorar mientras train sigue mejorando, hay sobreajuste.
    """
    import matplotlib.pyplot as plt

    n = len(historias)
    fig, ejes = plt.subplots(1, n, figsize=(5.5 * n, 4), squeeze=False)
    for eje, (nombre, hist) in zip(ejes[0], historias.items()):
        h = hist.history if hasattr(hist, "history") else hist
        if metrica in h:
            eje.plot(h[metrica], label=f"train {metrica}")
        if f"val_{metrica}" in h:
            eje.plot(h[f"val_{metrica}"], label=f"val {metrica}")
        eje.set_title(nombre, fontsize=10)
        eje.set_xlabel("época")
        eje.set_ylabel(metrica)
        eje.legend(fontsize=8)
        eje.grid(alpha=0.3)
    fig.suptitle(titulo or f"Curvas de aprendizaje — {metrica}")
    plt.tight_layout()
    return fig


def graficar_matriz_confusion(r: dict, eje=None):
    """Matriz de confusión con filas = clase real y columnas = predicción
    (la convención de scikit-learn; invertir los ejes es un error clásico)."""
    import matplotlib.pyplot as plt

    if eje is None:
        _, eje = plt.subplots(figsize=(4.2, 3.8))
    m = np.array([[r["VN"], r["FP"]], [r["FN"], r["VP"]]])
    eje.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            eje.text(j, i, f"{m[i, j]}", ha="center", va="center",
                     color="white" if m[i, j] > m.max() / 2 else "black", fontsize=13)
    eje.set_xticks([0, 1], ["pred Hem", "pred ALL"])
    eje.set_yticks([0, 1], ["real Hem", "real ALL"])
    eje.set_xlabel("Predicción")
    eje.set_ylabel("Etiqueta real")
    eje.set_title(r["modelo"], fontsize=10)
    return eje


def graficar_roc(curvas: dict, titulo: str = "Curvas ROC"):
    """Superpone las curvas ROC de varios modelos.

    `curvas` es {nombre: (y_true, p_prob)}.
    """
    import matplotlib.pyplot as plt

    fig, eje = plt.subplots(figsize=(5.5, 5))
    for nombre, (y, p) in curvas.items():
        y = np.asarray(y).astype(int).ravel()
        p = np.asarray(p, dtype=float).ravel()
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        eje.plot(fpr, tpr, label=f"{nombre} (AUC={roc_auc_score(y, p):.3f})")
    eje.plot([0, 1], [0, 1], "k--", alpha=0.4, label="azar (AUC=0.500)")
    eje.set_xlabel("1 - especificidad (tasa de falsos positivos)")
    eje.set_ylabel("sensibilidad (tasa de verdaderos positivos)")
    eje.set_title(titulo)
    eje.legend(fontsize=8, loc="lower right")
    eje.grid(alpha=0.3)
    plt.tight_layout()
    return fig
