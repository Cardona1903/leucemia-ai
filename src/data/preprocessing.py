"""Preprocesamiento de imágenes C-NMC 2019 (carga, normalización,
augmentación, split train/val/test con semilla fija).

Fase 1 — SOLO datos públicos (C-NMC 2019). No recibir datos de pacientes.

Este módulo NO copia imágenes a data/processed/. En su lugar genera
MANIFIESTOS de split (CSV con rutas relativas al filesystem local) y un
log de transformaciones (JSON), que son reproducibles, trazables y livianos.
data/processed/ permanece en .gitignore: nada de esto se versiona en git.

Convención de etiquetas (fijada por decisión de proyecto, no cambiar aquí):
    ALL (leucemia, carpeta 'all') = 1  → clase POSITIVA
    Hem (normal, carpeta 'hem')   = 0  → clase negativa

El split train/val/test es DISJUNTO POR SUJETO dentro de training_data:
ningún subject_id aparece en más de un split, para evitar data leakage
(células del mismo paciente repartidas entre train y validación/test).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

LABEL_MAP = {"all": (1, "ALL"), "hem": (0, "Hem")}

# Conteos oficiales de TCIA para training_data del C-NMC 2019.
EXPECTED_SUBJECTS = {"ALL": 47, "Hem": 26}
EXPECTED_IMAGES = {"ALL": 7272, "Hem": 3389}


def set_seeds(seed: int) -> None:
    """Fija la semilla en random, numpy y tensorflow para reproducibilidad
    total ("Restart & Run all" produce el mismo resultado)."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_subject_id(filename: str) -> str:
    """Extrae el subject_id del nombre de archivo: el token justo después
    de 'UID_', separando por '_'.

    Ej.: "UID_H10_1_1.bmp" -> "H10"; "UID_23_5_2.bmp" -> "23".
    """
    parts = filename.split("_")
    if len(parts) < 2 or parts[0] != "UID":
        raise ValueError(
            f"No se pudo parsear subject_id desde el nombre de archivo: '{filename}' "
            "(se esperaba el patrón 'UID_<subject_id>_...')."
        )
    return parts[1]


def _find_training_data_dir(raw_root: Path) -> Path:
    matches = [p for p in raw_root.rglob("training_data") if p.is_dir()]
    if not matches:
        raise FileNotFoundError(
            f"No se encontró una carpeta 'training_data' bajo '{raw_root}'. "
            "Verifica que el dataset ya fue descargado (src/data/download.py)."
        )
    return matches[0]


def build_file_index(raw_root: str | Path) -> pd.DataFrame:
    """Recorre training_data/fold_*/{all,hem} bajo `raw_root` y construye un
    índice de archivos con columnas: filepath, subject_id, label, label_name.

    label proviene de la carpeta contenedora (all->1, hem->0), NO del nombre
    del archivo. Imprime y verifica los conteos contra los oficiales de TCIA,
    advirtiendo (sin fallar) si no coinciden.
    """
    raw_root = Path(raw_root)
    training_root = _find_training_data_dir(raw_root)

    records = []
    for fold_dir in sorted(training_root.glob("fold_*")):
        for class_dirname, (label, label_name) in LABEL_MAP.items():
            class_dir = fold_dir / class_dirname
            if not class_dir.is_dir():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                records.append(
                    {
                        "filepath": str(img_path),
                        "subject_id": parse_subject_id(img_path.name),
                        "label": label,
                        "label_name": label_name,
                    }
                )

    df = pd.DataFrame.from_records(
        records, columns=["filepath", "subject_id", "label", "label_name"]
    )
    _verify_file_index(df)
    return df


def _verify_file_index(df: pd.DataFrame) -> None:
    total_images = len(df)
    total_subjects = df["subject_id"].nunique() if total_images else 0

    print("\nÍndice de archivos construido:")
    print(f"  Total imágenes: {total_images}")
    print(f"  Total sujetos únicos: {total_subjects}")

    for label_name in ("ALL", "Hem"):
        subset = df[df["label_name"] == label_name]
        n_images = len(subset)
        n_subjects = subset["subject_id"].nunique()
        print(f"  {label_name:<5} -> {n_subjects} sujetos, {n_images} imágenes")

        expected_subjects = EXPECTED_SUBJECTS[label_name]
        expected_images = EXPECTED_IMAGES[label_name]
        if n_subjects != expected_subjects or n_images != expected_images:
            print(
                f"    ADVERTENCIA: no coincide con lo oficial de TCIA "
                f"(esperado {expected_subjects} sujetos, {expected_images} imágenes). "
                "Revisa el parseo de subject_id o la estructura del mirror."
            )


def _assert_one_label_per_subject(df: pd.DataFrame) -> None:
    """Verifica que cada subject_id tenga UNA sola etiqueta.

    Todo el split disjunto por sujeto descansa en este supuesto: si dos
    pacientes distintos terminaran con el mismo subject_id (por ejemplo,
    porque el mirror de Kaggle renombró archivos y un sujeto ALL '10' choca
    con un sujeto Hem '10'), `groupby(...).first()` se quedaría en silencio
    con una sola de las dos etiquetas y el split dejaría de proteger contra
    la fuga de información, sin lanzar ningún error.
    """
    if df.empty:
        return

    labels_por_sujeto = df.groupby("subject_id")["label"].nunique()
    conflictivos = labels_por_sujeto[labels_por_sujeto > 1]
    if len(conflictivos) > 0:
        raise ValueError(
            "Hay subject_id con más de una etiqueta, así que el split por "
            "sujeto NO es confiable. Revisa parse_subject_id y los nombres de "
            f"archivo del mirror. Sujetos afectados: {sorted(conflictivos.index)[:10]}"
        )


def subject_disjoint_split(
    df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Divide `df` en train/val/test de forma DISJUNTA POR SUJETO,
    estratificada por clase a nivel de sujeto.

    Cada sujeto pertenece a una sola clase (todas sus imágenes comparten
    label), por lo que estratificar el split de subject_id por su label es
    equivalente a agrupar por sujeto y estratificar por clase. Ese supuesto
    se VERIFICA (no se asume) con _assert_one_label_per_subject.
    """
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac debe ser menor que 1.0")

    _assert_one_label_per_subject(df)

    subjects = df.groupby("subject_id")["label"].first().reset_index()

    train_val_ids, test_ids = train_test_split(
        subjects["subject_id"],
        test_size=test_frac,
        stratify=subjects["label"],
        random_state=seed,
    )

    train_val_labels = subjects.set_index("subject_id").loc[train_val_ids, "label"]
    val_relative_frac = val_frac / (1.0 - test_frac)
    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=val_relative_frac,
        stratify=train_val_labels,
        random_state=seed,
    )

    train_ids, val_ids, test_ids = set(train_ids), set(val_ids), set(test_ids)

    assert train_ids.isdisjoint(val_ids), "Leakage: hay sujetos compartidos entre train y val."
    assert train_ids.isdisjoint(test_ids), "Leakage: hay sujetos compartidos entre train y test."
    assert val_ids.isdisjoint(test_ids), "Leakage: hay sujetos compartidos entre val y test."

    return {
        "train": df[df["subject_id"].isin(train_ids)].reset_index(drop=True),
        "val": df[df["subject_id"].isin(val_ids)].reset_index(drop=True),
        "test": df[df["subject_id"].isin(test_ids)].reset_index(drop=True),
    }


def load_prelim_test(raw_root: str | Path) -> pd.DataFrame:
    """Carga el TEST PRELIMINAR del reto (`validation_data`) con sus etiquetas.

    Es el único conjunto de test de C-NMC 2019 con etiquetas públicas: 1.867
    imágenes de 28 pacientes que no están en `training_data`. Sirve como
    conjunto de prueba EXTERNO, independiente de cómo se haya partido el
    conjunto de entrenamiento.

    Sus archivos se llaman `1.bmp`, `2.bmp`… y no llevan el identificador de
    paciente en el nombre, pero el CSV de etiquetas conserva el nombre
    original en la columna `Patient_ID` (p. ej. `UID_57_29_1_all.bmp`), así
    que el paciente sí se puede recuperar.

    Devuelve las mismas columnas que `build_file_index`
    (filepath, subject_id, label, label_name), para que todo el resto del
    pipeline funcione igual.
    """
    raw_root = Path(raw_root)

    candidatos = sorted(raw_root.rglob("*prelim*labels*.csv"))
    if not candidatos:
        raise FileNotFoundError(
            f"No se encontró el CSV de etiquetas del test preliminar bajo '{raw_root}'. "
            "Se buscó un archivo que coincida con '*prelim*labels*.csv'."
        )

    # Si hay varios candidatos, se elige el primero que REALMENTE tenga las
    # tres columnas necesarias, en vez de confiar en el orden del glob.
    ruta_csv = tabla = col_original = col_archivo = col_etiqueta = None
    diagnostico = []
    for candidato in candidatos:
        posible = pd.read_csv(candidato)
        columnas = {c.lower().strip(): c for c in posible.columns}
        o, a, e = (columnas.get("patient_id"), columnas.get("new_names"),
                   columnas.get("labels"))
        if all(c is not None for c in (o, a, e)):
            ruta_csv, tabla = candidato, posible
            col_original, col_archivo, col_etiqueta = o, a, e
            break
        diagnostico.append(f"  {candidato.name}: columnas {list(posible.columns)}")

    if ruta_csv is None:
        raise ValueError(
            "Ningún CSV candidato tiene las columnas esperadas "
            "(Patient_ID, new_names, labels). Revisados:\n" + "\n".join(diagnostico)
        )

    # La carpeta de imágenes es hermana del CSV y contiene los .bmp.
    carpeta = None
    for p in sorted(ruta_csv.parent.rglob("*")):
        if p.is_dir() and next(p.glob("*.bmp"), None) is not None:
            carpeta = p
            break
    if carpeta is None:
        raise FileNotFoundError(
            f"No se encontró la carpeta con las imágenes .bmp cerca de '{ruta_csv}'."
        )

    df = pd.DataFrame(
        {
            "filepath": [str(carpeta / str(n)) for n in tabla[col_archivo]],
            "subject_id": [parse_subject_id(str(n)) for n in tabla[col_original]],
            "label": tabla[col_etiqueta].astype(int).values,
        }
    )
    df["label_name"] = df["label"].map({1: "ALL", 0: "Hem"})

    faltan = [p for p in df["filepath"] if not Path(p).is_file()]
    if faltan:
        raise FileNotFoundError(
            f"{len(faltan)} imágenes del CSV no existen en disco. Primera: {faltan[0]}"
        )

    print(f"Test externo (preliminar) cargado desde '{ruta_csv.name}':")
    print(f"  {len(df)} imágenes | {df['subject_id'].nunique()} pacientes")
    print(f"  ALL: {int((df['label'] == 1).sum())} | Hem: {int((df['label'] == 0).sum())} "
          f"({100 * df['label'].mean():.1f}% positivo)")
    return df


def subject_disjoint_train_val(
    df: pd.DataFrame, val_frac: float = 0.15, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Reparte en SOLO entrenamiento y validación, disjunto por paciente.

    Existe para cuando hay un conjunto de prueba externo real (como el test
    preliminar de C-NMC, con 28 pacientes propios). En ese caso reservar
    además un test interno desperdicia pacientes de entrenamiento sin aportar
    nada: la evaluación honesta ya la da la cohorte externa.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac debe estar en (0, 1); recibido {val_frac}")

    _assert_one_label_per_subject(df)
    subjects = df.groupby("subject_id")["label"].first().reset_index()

    train_ids, val_ids = train_test_split(
        subjects["subject_id"],
        test_size=val_frac,
        stratify=subjects["label"],
        random_state=seed,
    )
    train_ids, val_ids = set(train_ids), set(val_ids)
    assert train_ids.isdisjoint(val_ids), "Leakage: pacientes compartidos entre train y val."

    return {
        "train": df[df["subject_id"].isin(train_ids)].reset_index(drop=True),
        "val": df[df["subject_id"].isin(val_ids)].reset_index(drop=True),
    }


def random_image_split(
    df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Partición INGENUA a nivel de imagen, estratificada por clase.

    ⚠️ ESTA PARTICIÓN TIENE FUGA DE INFORMACIÓN A PROPÓSITO. Baraja todas las
    imágenes sin mirar de qué paciente vienen, así que células del mismo
    paciente terminan repartidas entre entrenamiento, validación y prueba. Es
    exactamente lo que NO hay que hacer.

    Existe porque es el brazo de comparación del experimento: sirve para medir
    cuánto infla las métricas ese error metodológico frente a
    `subject_disjoint_split`. Las métricas que salgan de aquí no describen el
    desempeño real del modelo sobre pacientes nuevos.

    Devuelve los mismos tres splits y además imprime cuántos pacientes quedan
    compartidos entre conjuntos, que es la magnitud de la fuga.
    """
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac debe ser menor que 1.0")

    idx_train_val, idx_test = train_test_split(
        df.index, test_size=test_frac, stratify=df["label"], random_state=seed
    )
    val_relative_frac = val_frac / (1.0 - test_frac)
    idx_train, idx_val = train_test_split(
        idx_train_val,
        test_size=val_relative_frac,
        stratify=df.loc[idx_train_val, "label"],
        random_state=seed,
    )

    splits = {
        "train": df.loc[idx_train].reset_index(drop=True),
        "val": df.loc[idx_val].reset_index(drop=True),
        "test": df.loc[idx_test].reset_index(drop=True),
    }

    suj = {k: set(v["subject_id"]) for k, v in splits.items()}
    print("Partición ALEATORIA por imagen (con fuga, a propósito):")
    print(f"  pacientes compartidos train∩val  : {len(suj['train'] & suj['val'])}")
    print(f"  pacientes compartidos train∩test : {len(suj['train'] & suj['test'])}")
    print(f"  pacientes compartidos val∩test   : {len(suj['val'] & suj['test'])}")
    compartidos = len(suj["train"] & suj["test"])
    total_test = len(suj["test"])
    if total_test:
        print(f"  => el {100*compartidos/total_test:.1f}% de los pacientes del test "
              "también aparecen en entrenamiento.")

    return splits


AUMENTACIONES = ("geometrica", "tincion")


def _capas_aumentacion(tipo: str, seed: int) -> tf.keras.Sequential:
    """Construye el bloque de aumentación.

    "geometrica" — volteos, rotación, zoom y contraste leve. Cambia la
        posición y la orientación de la célula, no su color.

    "tincion" — lo anterior más variación de brillo, tono y saturación. La
        intensidad y el matiz de la tinción de Giemsa varían entre
        laboratorios, y esa diferencia es una de las causas de que un modelo
        entrenado en una cohorte falle en otra. Perturbar el color durante el
        entrenamiento obliga al modelo a apoyarse en la morfología en lugar
        del tono, que es justo lo que debería hacer.

    Todas las capas operan sobre píxeles en [0, 255].
    """
    if tipo not in AUMENTACIONES:
        raise ValueError(f"Aumentación '{tipo}' desconocida. Opciones: {AUMENTACIONES}")

    capas = [
        tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
        tf.keras.layers.RandomRotation(0.1, seed=seed),
        tf.keras.layers.RandomZoom(0.1, seed=seed),
        tf.keras.layers.RandomContrast(0.1, seed=seed),
    ]
    if tipo == "tincion":
        capas += [
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255), seed=seed),
            tf.keras.layers.RandomHue(0.06, value_range=(0, 255), seed=seed),
            tf.keras.layers.RandomSaturation(0.25, value_range=(0, 255), seed=seed),
        ]
    return tf.keras.Sequential(capas, name=f"aumentacion_{tipo}")


def make_dataset(
    df_split: pd.DataFrame,
    img_size: int = 224,
    batch_size: int = 32,
    augment: bool = False,
    shuffle: bool | None = None,
    preprocess=None,
    seed: int = 42,
    cache: bool = False,
    aumentacion: str = "geometrica",
) -> tf.data.Dataset:
    """Construye un tf.data.Dataset a partir de un split (DataFrame con
    columnas filepath/label).

    Orden del pipeline (el orden importa):
        barajar RUTAS -> cargar BMP -> redimensionar -> batch
        -> augmentar (solo train) -> preprocesar por arquitectura -> prefetch

    Por qué se baraja ANTES de cargar: el buffer de `shuffle` guarda en RAM
    todo lo que haya pasado por el pipeline hasta ese punto. Si se baraja
    después de decodificar, el buffer guarda IMÁGENES: con ~7.400 imágenes de
    224x224x3 en float32 son ~4,5 GB, suficiente para tumbar la sesión de
    Colab. Barajando las rutas (strings) el buffer ocupa unos pocos MB.

    Parámetros
    ----------
    preprocess : callable | None
        Preprocesamiento ESPECÍFICO DE LA ARQUITECTURA, aplicado al final.
        - None -> los píxeles quedan en [0, 255]. Es lo que espera EfficientNet
          en Keras, porque el modelo trae su propia capa de normalización
          interna (su `preprocess_input` no hace nada).
        - CNN desde cero: tf.keras.layers.Rescaling(1./255)
        - ResNet50: tf.keras.applications.resnet50.preprocess_input
        NUNCA normalizar aquí "por defecto": eso provoca doble normalización
        silenciosa en los modelos preentrenados, que degrada el desempeño sin
        lanzar ningún error.
    shuffle : bool | None
        Si es None, se baraja cuando augment=True (el caso típico de train).
        Se puede forzar para separar las dos decisiones.
    cache : bool
        Guarda en RAM las imágenes ya decodificadas y redimensionadas, como
        uint8. Decodificar 450x450 BMP en cada época es lo que domina el
        tiempo de entrenamiento; cachear lo elimina a partir de la segunda.
        A 224x224 cada imagen ocupa 150 KB, así que las ~9.000 de
        entrenamiento caben en 1,4 GB.
    aumentacion : str
        "geometrica" (por defecto) o "tincion". Ver `_capas_aumentacion`.
    """
    if shuffle is None:
        shuffle = augment

    # Permutación completa de las filas antes de construir el pipeline: es
    # gratis y garantiza buena mezcla aunque después el buffer sea acotado.
    if shuffle:
        df_split = df_split.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    filepaths = df_split["filepath"].astype(str).tolist()
    labels = df_split["label"].astype("int32").tolist()

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))

    # 1) Cargar y redimensionar. Se guarda como uint8 para que el caché ocupe
    #    la cuarta parte que en float32.
    def _load(filepath, label):
        image_bytes = tf.io.read_file(filepath)
        image = tf.io.decode_bmp(image_bytes, channels=3)
        image = tf.image.resize(image, [img_size, img_size])
        image = tf.cast(tf.round(image), tf.uint8)
        image.set_shape([img_size, img_size, 3])
        return image, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)

    if cache:
        ds = ds.cache()

    # 2) Barajar. Con caché el buffer guarda imágenes, así que se acota; sin
    #    caché el barajado va sobre el resultado de la carga, igualmente
    #    acotado. La permutación inicial del DataFrame cubre la mezcla global.
    if shuffle:
        ds = ds.shuffle(
            buffer_size=min(len(filepaths), 2048), seed=seed,
            reshuffle_each_iteration=True,
        )

    # 3) Batch antes de augmentar: las capas Random* de Keras son bastante más
    #    rápidas sobre lotes y siguen generando aleatoriedad por muestra.
    ds = ds.batch(batch_size)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y),
                num_parallel_calls=tf.data.AUTOTUNE)

    # 4) Augmentación SOLO en train.
    if augment:
        augmentation = _capas_aumentacion(aumentacion, seed)
        ds = ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    # 5) Preprocesamiento de la arquitectura, al final y sobre la imagen ya
    #    augmentada (ResNet, por ejemplo, reordena canales y resta medias:
    #    augmentar después de eso no tendría sentido).
    if preprocess is not None:
        ds = ds.map(
            lambda x, y: (preprocess(x), y), num_parallel_calls=tf.data.AUTOTUNE
        )

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def save_manifests(splits: dict[str, pd.DataFrame], out_dir: str | Path = "data/processed/splits") -> None:
    """Guarda train.csv, val.csv, test.csv con columnas
    filepath, subject_id, label, label_name, split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in splits.items():
        out_df = split_df.copy()
        out_df["split"] = split_name
        out_df = out_df[["filepath", "subject_id", "label", "label_name", "split"]]
        out_df.to_csv(out_dir / f"{split_name}.csv", index=False)


def _split_stats(split_df: pd.DataFrame) -> dict:
    n_images = len(split_df)
    n_subjects = split_df["subject_id"].nunique()
    n_all = int((split_df["label"] == 1).sum())
    n_hem = int((split_df["label"] == 0).sum())
    pct_positive = round(n_all / n_images, 4) if n_images else 0.0
    return {
        "n_subjects": n_subjects,
        "n_images": n_images,
        "n_ALL": n_all,
        "n_Hem": n_hem,
        "pct_positive": pct_positive,
    }


def write_transforms_log(
    splits: dict[str, pd.DataFrame],
    img_size: int,
    val_frac: float,
    test_frac: float,
    seed: int,
    out_path: str | Path = "data/processed/transforms_log.json",
    normalization: str = (
        "ninguna en el pipeline de datos; se aplica por arquitectura vía "
        "make_dataset(preprocess=...). Las imágenes salen del pipeline en [0, 255]."
    ),
) -> None:
    """Guarda un JSON con todo lo que define el preprocesamiento, para
    trazabilidad reproducible (RF2): tamaño de imagen, normalización,
    augmentaciones y parámetros, semilla, fracciones de split y estadísticas
    por split."""
    log = {
        "img_size": img_size,
        "normalization": normalization,
        "augmentation": {
            "applied_to": "train only (nunca val/test)",
            "layers": [
                {"name": "RandomFlip", "params": {"mode": "horizontal_and_vertical"}},
                {"name": "RandomRotation", "params": {"factor": 0.1}},
                {"name": "RandomZoom", "params": {"height_factor": 0.1}},
                {"name": "RandomContrast", "params": {"factor": 0.1}},
            ],
        },
        "seed": seed,
        "split_fractions": {
            "train": round(1.0 - val_frac - test_frac, 4),
            "val": val_frac,
            "test": test_frac,
        },
        "label_convention": {"ALL": 1, "Hem": 0, "positive_class": "ALL"},
        "splits": {name: _split_stats(split_df) for name, split_df in splits.items()},
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)


def _print_verification_table(splits: dict[str, pd.DataFrame]) -> None:
    print(f"\n{'split':<8}{'#sujetos':>10}{'#imágenes':>12}{'#ALL':>8}{'#Hem':>8}{'%positivo':>12}")
    print("-" * 58)
    for name in ("train", "val", "test"):
        stats = _split_stats(splits[name])
        pct = stats["pct_positive"] * 100
        print(
            f"{name:<8}{stats['n_subjects']:>10}{stats['n_images']:>12}"
            f"{stats['n_ALL']:>8}{stats['n_Hem']:>8}{pct:>11.1f}%"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Construye el índice de archivos de C-NMC 2019, genera un split "
            "train/val/test disjunto por sujeto y guarda manifiestos CSV + "
            "log de transformaciones. No copia imágenes a data/processed/."
        )
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("DATA_RAW_DIR", "./data/raw"),
        help="Carpeta raíz donde está el dataset descargado (default: $DATA_RAW_DIR o './data/raw').",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help=(
            "Tamaño (lado) de imagen (default: 224). Se usa 224 para que la CNN "
            "desde cero y los modelos preentrenados se comparen a la MISMA "
            "resolución; si no, la resolución contamina la comparación."
        ),
    )
    parser.add_argument("--val-frac", type=float, default=0.15, help="Fracción de sujetos para validación (default: 0.15).")
    parser.add_argument("--test-frac", type=float, default=0.15, help="Fracción de sujetos para test (default: 0.15).")
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("RANDOM_SEED", 42)),
        help="Semilla de reproducibilidad (default: $RANDOM_SEED o 42).",
    )
    parser.add_argument("--out-dir", default="data/processed", help="Carpeta de salida para manifiestos y log (default: 'data/processed').")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seeds(args.seed)

    df = build_file_index(args.data_root)
    splits = subject_disjoint_split(df, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)

    _print_verification_table(splits)
    print("\n✅ sin solapamiento de sujetos entre splits")

    save_manifests(splits, out_dir=Path(args.out_dir) / "splits")
    write_transforms_log(
        splits,
        img_size=args.img_size,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        out_path=Path(args.out_dir) / "transforms_log.json",
    )
    print(f"\nManifiestos y log guardados en '{args.out_dir}' (no versionado en git).")
