"""Arquitecturas para la clasificación binaria ALL (1) vs. Hem (0).

Decisión de diseño importante: **cada modelo normaliza sus propias entradas**.

El pipeline de datos (`src/data/preprocessing.make_dataset`) entrega siempre
imágenes en el rango [0, 255] y NO normaliza. La normalización vive dentro
del modelo, como su primera capa. Razón: cada arquitectura preentrenada
espera un rango distinto, y tener la normalización en el pipeline obliga a
recordar cuál corresponde a cuál. Centralizarla en el modelo elimina de raíz
la doble normalización, que degrada el desempeño sin lanzar ningún error.

Casos concretos:
    - CNN desde cero  -> Rescaling(1/255), definido aquí.
    - EfficientNetB0  -> NADA. El modelo de Keras trae su propia capa de
      normalización interna y espera [0, 255]; su `preprocess_input` es una
      función que no hace nada (existe solo por consistencia de la API).
    - ResNet50 / MobileNetV2 / DenseNet121 -> su `preprocess_input` SÍ es
      obligatorio, y se inserta como capa.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ENTRADA_POR_DEFECTO = (224, 224, 3)

# Registro de arquitecturas preentrenadas disponibles. `preprocess` es None
# cuando el modelo ya normaliza internamente.
BACKBONES: dict[str, dict] = {
    "EfficientNetB0": {
        "constructor": keras.applications.EfficientNetB0,
        "preprocess": None,
        "nota": "Normaliza internamente; espera [0, 255]. No aplicar Rescaling.",
    },
    "ResNet50": {
        "constructor": keras.applications.ResNet50,
        "preprocess": keras.applications.resnet50.preprocess_input,
        "nota": "Requiere preprocess_input (resta medias de ImageNet y pasa a BGR).",
    },
    "MobileNetV2": {
        "constructor": keras.applications.MobileNetV2,
        "preprocess": keras.applications.mobilenet_v2.preprocess_input,
        "nota": "Requiere preprocess_input (escala a [-1, 1]).",
    },
    "DenseNet121": {
        "constructor": keras.applications.DenseNet121,
        "preprocess": keras.applications.densenet.preprocess_input,
        "nota": "Requiere preprocess_input (escala y normaliza por canal).",
    },
}

# Métricas que se vigilan durante el entrenamiento. El accuracy va de último
# a propósito: con un desbalance de 2,1:1 es la métrica que más engaña.
def _metricas_clinicas() -> list:
    return [
        keras.metrics.AUC(name="auc"),
        keras.metrics.AUC(name="pr_auc", curve="PR"),
        keras.metrics.Recall(name="sensibilidad"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.BinaryAccuracy(name="accuracy"),
    ]


def compilar(modelo: keras.Model, lr: float = 1e-3) -> keras.Model:
    """Compila para clasificación binaria con las métricas clínicas."""
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=_metricas_clinicas(),
    )
    return modelo


def construir_cnn_base(
    input_shape: tuple[int, int, int] = ENTRADA_POR_DEFECTO,
    filtros: tuple[int, ...] = (32, 64, 128, 256),
    dropout: float = 0.4,
    lr: float = 1e-3,
    nombre: str = "cnn_base",
) -> keras.Model:
    """CNN entrenada desde cero: el modelo BASELINE del proyecto.

    Cuatro bloques `Conv2D -> BatchNorm -> ReLU -> MaxPool`, con el número de
    filtros duplicándose en cada bloque, y una cabeza
    `GlobalAveragePooling -> Dropout -> Dense(1, sigmoid)`.

    Se usa GlobalAveragePooling y no Flatten porque Flatten sobre un mapa de
    7x7x256 generaría más de 12.000 entradas a la capa densa, con muchísimos
    parámetros y sobreajuste casi garantizado con 10.000 imágenes.
    """
    entrada = layers.Input(shape=input_shape, name="imagen")

    # El pipeline entrega [0, 255]; aquí sí normalizamos, porque esta red se
    # entrena desde cero y no hereda ninguna convención de ImageNet.
    x = layers.Rescaling(1.0 / 255, name="normalizacion")(entrada)

    for i, n in enumerate(filtros, start=1):
        x = layers.Conv2D(n, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.Activation("relu", name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    salida = layers.Dense(1, activation="sigmoid", name="prob_ALL")(x)

    return compilar(keras.Model(entrada, salida, name=nombre), lr=lr)


def construir_modelo_tl(
    backbone: str = "EfficientNetB0",
    input_shape: tuple[int, int, int] = ENTRADA_POR_DEFECTO,
    dropout: float = 0.3,
    lr: float = 1e-3,
    nombre: str | None = None,
    pesos: str | None = "imagenet",
) -> keras.Model:
    """Modelo de Transfer Learning con el backbone COMPLETAMENTE congelado.

    Esta es la fase 1 del transfer learning: solo se entrena la cabeza nueva.
    Para la fase 2 (ajuste fino) usar `descongelar_desde`.

    `pesos="imagenet"` es lo normal. `pesos=None` existe solo para poder
    probar la estructura del modelo en entornos sin acceso a internet.
    """
    if backbone not in BACKBONES:
        raise ValueError(
            f"Backbone '{backbone}' no registrado. Disponibles: {list(BACKBONES)}"
        )
    cfg = BACKBONES[backbone]

    base = cfg["constructor"](
        include_top=False, weights=pesos, input_shape=input_shape
    )
    base.trainable = False

    entrada = layers.Input(shape=input_shape, name="imagen")

    # Normalización propia de la arquitectura (None cuando el modelo ya la trae).
    if cfg["preprocess"] is not None:
        x = layers.Lambda(cfg["preprocess"], name="preprocess_arquitectura")(entrada)
    else:
        x = entrada

    # training=False mantiene las BatchNorm del backbone en modo inferencia,
    # usando las estadísticas aprendidas en ImageNet en vez de recalcularlas
    # con lotes pequeños de nuestro dataset.
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    salida = layers.Dense(1, activation="sigmoid", name="prob_ALL")(x)

    modelo = keras.Model(entrada, salida, name=nombre or f"tl_{backbone.lower()}")
    modelo._backbone_nombre = backbone  # para poder descongelarlo después
    return compilar(modelo, lr=lr)


def descongelar_desde(
    modelo: keras.Model, desde: int, lr: float = 1e-5
) -> keras.Model:
    """Fase 2 del transfer learning: descongela el backbone desde la capa
    `desde` en adelante y recompila con un learning rate MUCHO más bajo.

    Dos detalles que no son opcionales:

    1. El learning rate baja (típicamente 1e-5): con el lr original, los
       gradientes grandes de la cabeza recién inicializada destruirían los
       pesos preentrenados en los primeros lotes.
    2. Las capas BatchNormalization se dejan CONGELADAS aunque estén dentro
       del rango descongelado. Si se entrenan, recalculan sus medias y
       varianzas con nuestros lotes, lo que desestabiliza el backbone. Es el
       error más común al hacer ajuste fino.

    Devuelve el mismo modelo, ya recompilado.
    """
    base = None
    for capa in modelo.layers:
        if isinstance(capa, keras.Model):
            base = capa
            break
    if base is None:
        raise ValueError("No se encontró el backbone dentro del modelo.")

    base.trainable = True
    congeladas_bn = 0
    for i, capa in enumerate(base.layers):
        if i < desde:
            capa.trainable = False
        elif isinstance(capa, layers.BatchNormalization):
            capa.trainable = False
            congeladas_bn += 1

    entrenables = sum(1 for c in base.layers if c.trainable)
    print(f"Backbone '{getattr(modelo, '_backbone_nombre', '?')}': "
          f"{len(base.layers)} capas totales, {desde} congeladas por índice, "
          f"{congeladas_bn} BatchNorm congeladas adicionales, "
          f"{entrenables} entrenables.")
    print(f"Parámetros entrenables: {_contar_entrenables(modelo):,}")

    return compilar(modelo, lr=lr)


def _contar_entrenables(modelo: keras.Model) -> int:
    return int(sum(np.prod(v.shape) for v in modelo.trainable_weights))


def calcular_class_weight(etiquetas) -> dict[int, float]:
    """Pesos de clase balanceados, para que los errores sobre la clase
    minoritaria (Hem) pesen más y el modelo no se incline a predecir
    siempre ALL.

    Equivale a `class_weight='balanced'` de scikit-learn:
        peso_c = n_total / (n_clases * n_c)
    """
    etiquetas = np.asarray(etiquetas).astype(int)
    clases, conteos = np.unique(etiquetas, return_counts=True)
    n_total, n_clases = len(etiquetas), len(clases)
    pesos = {int(c): float(n_total / (n_clases * n)) for c, n in zip(clases, conteos)}
    return pesos


def callbacks_estandar(
    ruta_checkpoint: str | None = None,
    paciencia_parada: int = 6,
    paciencia_lr: int = 3,
    monitor: str = "val_auc",
) -> list:
    """Callbacks comunes a todos los experimentos.

    Se monitorea `val_auc` y no `val_loss` ni `val_accuracy`: con clases
    desbalanceadas, el AUC refleja la capacidad de ordenar casos positivos
    por encima de negativos independientemente del umbral, que es justo lo
    que interesa en un problema médico.
    """
    cbs = [
        keras.callbacks.EarlyStopping(
            monitor=monitor, mode="max", patience=paciencia_parada,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, mode="max", factor=0.5,
            patience=paciencia_lr, min_lr=1e-7, verbose=1,
        ),
    ]
    if ruta_checkpoint:
        # Se guardan SOLO los pesos, no el modelo completo. Los modelos de
        # Transfer Learning que llevan una capa Lambda con preprocess_input no
        # se re-serializan limpiamente en formato .keras; guardando pesos se
        # evita el problema y además es más rápido.
        if not str(ruta_checkpoint).endswith(".weights.h5"):
            raise ValueError(
                "ruta_checkpoint debe terminar en '.weights.h5' porque se "
                f"guardan solo los pesos. Recibido: '{ruta_checkpoint}'"
            )
        cbs.append(
            keras.callbacks.ModelCheckpoint(
                ruta_checkpoint, monitor=monitor, mode="max",
                save_best_only=True, save_weights_only=True, verbose=0,
            )
        )
    return cbs
