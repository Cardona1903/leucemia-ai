"""Pruebas de la arquitectura y de los ayudantes de entrenamiento.

Todas corren en CPU, en segundos y SIN acceso a internet: los modelos de
Transfer Learning se construyen con `pesos=None`, porque lo que se verifica
aquí es la ESTRUCTURA (qué está congelado, qué learning rate queda, qué
métricas se compilan), no el valor de los pesos preentrenados.

La prueba que de verdad importa es
`test_descongelar_desde_deja_batchnorm_congelado`: entrenar las capas
BatchNormalization durante el ajuste fino es el error más común del Transfer
Learning y no produce ningún mensaje de error, solo un modelo peor.
"""

import numpy as np
import pytest
from tensorflow import keras

from src.models.cnn import (
    BACKBONES,
    calcular_class_weight,
    callbacks_estandar,
    construir_cnn_base,
    construir_modelo_tl,
    descongelar_desde,
)

ENTRADA = (224, 224, 3)


# ---------------------------------------------------------------- CNN base
def test_cnn_base_tiene_salida_binaria():
    m = construir_cnn_base(input_shape=ENTRADA)
    assert m.output_shape == (None, 1)
    assert m.layers[-1].activation.__name__ == "sigmoid"


def test_cnn_base_predice_probabilidades_en_cero_uno():
    m = construir_cnn_base(input_shape=ENTRADA)
    x = np.random.default_rng(0).uniform(0, 255, size=(2, *ENTRADA)).astype("float32")
    p = m.predict(x, verbose=0)
    assert p.shape == (2, 1)
    assert np.all((p >= 0) & (p <= 1))


def test_cnn_base_es_pequena_frente_a_un_backbone():
    """El baseline debe ser un modelo chico: si crece al orden de millones
    de parámetros deja de ser comparable con un backbone preentrenado."""
    m = construir_cnn_base(input_shape=ENTRADA)
    assert m.count_params() < 1_000_000


# ------------------------------------------------------- Transfer Learning
def test_backbone_no_registrado_falla_con_mensaje_claro():
    with pytest.raises(ValueError, match="no registrado"):
        construir_modelo_tl(backbone="NoExiste", pesos=None)


def _backbone_de(modelo):
    for capa in modelo.layers:
        if isinstance(capa, keras.Model):
            return capa
    raise AssertionError("no se encontró el backbone dentro del modelo")


def test_tl_arranca_con_el_backbone_completamente_congelado():
    m = construir_modelo_tl(backbone="MobileNetV2", input_shape=ENTRADA, pesos=None)
    base = _backbone_de(m)
    assert base.trainable is False
    assert all(not c.trainable for c in base.layers)


def test_descongelar_desde_deja_batchnorm_congelado():
    """El punto crítico del ajuste fino: aunque las capas queden dentro del
    rango descongelado, las BatchNormalization siguen congeladas."""
    m = construir_modelo_tl(backbone="MobileNetV2", input_shape=ENTRADA, pesos=None)
    base = _backbone_de(m)
    corte = len(base.layers) // 2

    descongelar_desde(m, desde=corte)

    bn_entrenables = [
        c.name
        for c in base.layers
        if isinstance(c, keras.layers.BatchNormalization) and c.trainable
    ]
    assert bn_entrenables == [], f"BatchNorm entrenables: {bn_entrenables}"

    # y sí se descongeló algo: la prueba no pasa por no hacer nada
    assert any(c.trainable for c in base.layers[corte:])
    assert all(not c.trainable for c in base.layers[:corte])


def test_descongelar_baja_el_learning_rate():
    m = construir_modelo_tl(
        backbone="MobileNetV2", input_shape=ENTRADA, lr=1e-3, pesos=None
    )
    lr_antes = float(keras.backend.get_value(m.optimizer.learning_rate))
    descongelar_desde(m, desde=10, lr=1e-5)
    lr_despues = float(keras.backend.get_value(m.optimizer.learning_rate))
    assert lr_despues < lr_antes


def test_descongelar_sin_backbone_falla():
    m = construir_cnn_base(input_shape=ENTRADA)
    with pytest.raises(ValueError, match="backbone"):
        descongelar_desde(m, desde=1)


def test_todos_los_backbones_registrados_se_construyen():
    for nombre in BACKBONES:
        m = construir_modelo_tl(backbone=nombre, input_shape=ENTRADA, pesos=None)
        assert m.output_shape == (None, 1), nombre


# --------------------------------------------------------- pesos de clase
def test_class_weight_favorece_la_clase_minoritaria():
    etiquetas = [1] * 7272 + [0] * 3389  # el desbalance real de C-NMC
    pesos = calcular_class_weight(etiquetas)
    assert pesos[0] > pesos[1], "la clase Hem (minoritaria) debe pesar más"
    # formula balanceada: n_total / (n_clases * n_c)
    assert pesos[0] == pytest.approx(10661 / (2 * 3389))
    assert pesos[1] == pytest.approx(10661 / (2 * 7272))


def test_class_weight_de_clases_equilibradas_da_pesos_iguales():
    pesos = calcular_class_weight([0] * 50 + [1] * 50)
    assert pesos[0] == pytest.approx(1.0)
    assert pesos[1] == pytest.approx(1.0)


# ----------------------------------------------------- compilado y callbacks
def test_se_compila_con_auc_y_recall_no_solo_accuracy():
    """Con clases desbalanceadas el accuracy engaña: un modelo que dijera
    siempre 'ALL' acertaría el 68 %. Las métricas clínicas tienen que estar."""
    m = construir_cnn_base(input_shape=ENTRADA)
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 255, size=(4, *ENTRADA)).astype("float32")
    y = np.array([0, 1, 0, 1])
    # en Keras 3 los nombres de las métricas solo existen una vez evaluadas
    nombres = " ".join(m.evaluate(x, y, verbose=0, return_dict=True)).lower()
    assert "auc" in nombres, nombres
    assert "pr_auc" in nombres, nombres
    assert "sensibilidad" in nombres or "recall" in nombres, nombres


def test_callbacks_monitorean_val_auc_y_no_val_loss():
    cbs = callbacks_estandar()
    parada = next(c for c in cbs if isinstance(c, keras.callbacks.EarlyStopping))
    assert parada.monitor == "val_auc"
    assert parada.mode == "max"
    assert parada.restore_best_weights is True


def test_callbacks_incluyen_reduccion_de_lr():
    cbs = callbacks_estandar()
    assert any(isinstance(c, keras.callbacks.ReduceLROnPlateau) for c in cbs)
