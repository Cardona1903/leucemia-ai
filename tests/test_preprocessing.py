"""Tests del módulo de preprocesamiento (src/data/preprocessing.py).

Corren localmente sin necesidad del dataset real: usan nombres de archivo
de ejemplo y DataFrames sintéticos en lugar de imágenes en disco.
"""

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from PIL import Image

from src.data.preprocessing import (
    _capas_aumentacion,
    random_image_split,
    subject_disjoint_train_val,
    LABEL_MAP,
    make_dataset,
    parse_subject_id,
    subject_disjoint_split,
)


def test_subject_parse():
    assert parse_subject_id("UID_H10_1_1.bmp") == "H10"
    assert parse_subject_id("UID_23_5_2.bmp") == "23"


def test_subject_parse_invalid_name_raises():
    with pytest.raises(ValueError):
        parse_subject_id("not_a_valid_filename.bmp")


def test_label_convention():
    all_label, all_name = LABEL_MAP["all"]
    hem_label, hem_name = LABEL_MAP["hem"]
    assert (all_label, all_name) == (1, "ALL")
    assert (hem_label, hem_name) == (0, "Hem")


def _make_synthetic_df(n_all_subjects: int = 40, n_hem_subjects: int = 20, images_per_subject: int = 3) -> pd.DataFrame:
    records = []
    for i in range(n_all_subjects):
        subject_id = f"A{i}"
        for j in range(images_per_subject):
            records.append(
                {
                    "filepath": f"/fake/fold_0/all/UID_{subject_id}_{j}_1.bmp",
                    "subject_id": subject_id,
                    "label": 1,
                    "label_name": "ALL",
                }
            )
    for i in range(n_hem_subjects):
        subject_id = f"H{i}"
        for j in range(images_per_subject):
            records.append(
                {
                    "filepath": f"/fake/fold_0/hem/UID_{subject_id}_{j}_1.bmp",
                    "subject_id": subject_id,
                    "label": 0,
                    "label_name": "Hem",
                }
            )
    return pd.DataFrame.from_records(records)


def test_split_no_subject_overlap():
    df = _make_synthetic_df()
    splits = subject_disjoint_split(df, val_frac=0.2, test_frac=0.2, seed=42)

    train_ids = set(splits["train"]["subject_id"])
    val_ids = set(splits["val"]["subject_id"])
    test_ids = set(splits["test"]["subject_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    total_images = sum(len(split_df) for split_df in splits.values())
    assert total_images == len(df)

    all_subject_ids = set(df["subject_id"])
    assert train_ids | val_ids | test_ids == all_subject_ids


def test_split_reproducible():
    df = _make_synthetic_df()

    splits_a = subject_disjoint_split(df, val_frac=0.2, test_frac=0.2, seed=42)
    splits_b = subject_disjoint_split(df, val_frac=0.2, test_frac=0.2, seed=42)

    for split_name in ("train", "val", "test"):
        ids_a = set(splits_a[split_name]["subject_id"])
        ids_b = set(splits_b[split_name]["subject_id"])
        assert ids_a == ids_b


def test_split_rechaza_sujeto_con_dos_etiquetas():
    """Si un subject_id apareciera con dos etiquetas, el split por sujeto
    dejaría de proteger contra la fuga: debe fallar ruidosamente, no en
    silencio."""
    df = pd.DataFrame.from_records(
        [
            {"filepath": "/x/UID_10_1_1_all.bmp", "subject_id": "10", "label": 1, "label_name": "ALL"},
            {"filepath": "/x/UID_10_2_1_hem.bmp", "subject_id": "10", "label": 0, "label_name": "Hem"},
        ]
    )
    with pytest.raises(ValueError, match="más de una etiqueta"):
        subject_disjoint_split(df, val_frac=0.2, test_frac=0.2, seed=42)


def test_random_image_split_si_reparte_pacientes():
    """El split aleatorio por imagen DEBE repartir pacientes entre conjuntos:
    es el brazo con fuga del experimento y si no la tuviera, no serviría
    como comparación."""
    df = _make_synthetic_df()
    splits = random_image_split(df, val_frac=0.2, test_frac=0.2, seed=42)

    assert sum(len(v) for v in splits.values()) == len(df)
    suj = {k: set(v["subject_id"]) for k, v in splits.items()}
    assert suj["train"] & suj["test"], (
        "no hay pacientes compartidos: esta partición debería tener fuga"
    )


def test_los_dos_protocolos_diferencian_la_fuga():
    """Contraste directo entre los dos protocolos sobre los mismos datos."""
    df = _make_synthetic_df()
    estricto = subject_disjoint_split(df, val_frac=0.2, test_frac=0.2, seed=42)
    aleatorio = random_image_split(df, val_frac=0.2, test_frac=0.2, seed=42)

    comp_estricto = set(estricto["train"]["subject_id"]) & set(estricto["test"]["subject_id"])
    comp_aleatorio = set(aleatorio["train"]["subject_id"]) & set(aleatorio["test"]["subject_id"])

    assert len(comp_estricto) == 0
    assert len(comp_aleatorio) > 0


def test_train_val_usa_todos_los_pacientes():
    """El reparto sin test interno no debe perder ningún paciente: ese era
    justamente el desperdicio que corrige."""
    df = _make_synthetic_df()
    sp = subject_disjoint_train_val(df, val_frac=0.2, seed=42)

    tr = set(sp["train"]["subject_id"])
    va = set(sp["val"]["subject_id"])
    assert not (tr & va)
    assert tr | va == set(df["subject_id"])
    assert len(sp["train"]) + len(sp["val"]) == len(df)


@pytest.mark.parametrize("val_frac", [0.0, 1.0, -0.1, 1.5])
def test_train_val_rechaza_fracciones_invalidas(val_frac):
    with pytest.raises(ValueError):
        subject_disjoint_train_val(_make_synthetic_df(), val_frac=val_frac)


def test_aumentacion_tincion_agrega_capas_de_color():
    geo = _capas_aumentacion("geometrica", seed=1)
    tin = _capas_aumentacion("tincion", seed=1)

    nombres_tin = {type(c).__name__ for c in tin.layers}
    nombres_geo = {type(c).__name__ for c in geo.layers}

    assert nombres_geo < nombres_tin, "la de tinción debe ser un superconjunto"
    assert {"RandomBrightness", "RandomHue", "RandomSaturation"} <= nombres_tin
    assert not ({"RandomBrightness", "RandomHue", "RandomSaturation"} & nombres_geo)


def test_aumentacion_desconocida_falla():
    with pytest.raises(ValueError, match="desconocida"):
        _capas_aumentacion("inventada", seed=1)


@pytest.fixture
def df_imagenes(tmp_path):
    """Crea 8 BMP diminutos en disco y devuelve el DataFrame que los indexa."""
    rng = np.random.default_rng(0)
    registros = []
    for i in range(8):
        ruta = tmp_path / f"UID_{i}_1_1_all.bmp"
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(ruta)
        registros.append(
            {"filepath": str(ruta), "subject_id": str(i), "label": 1, "label_name": "ALL"}
        )
    return pd.DataFrame.from_records(registros)


def test_sin_preprocess_los_pixeles_quedan_en_0_255(df_imagenes):
    """Regresión del bug de doble normalización: el pipeline NO debe
    normalizar por su cuenta, porque EfficientNet ya lo hace internamente."""
    ds = make_dataset(df_imagenes, img_size=64, batch_size=8, augment=False, preprocess=None)
    x, _ = next(iter(ds))

    assert x.shape == (8, 64, 64, 3)
    assert float(tf.reduce_min(x)) >= 0.0
    assert float(tf.reduce_max(x)) > 1.0, (
        "las imágenes salieron en [0,1]: el pipeline está normalizando solo, "
        "lo que provoca doble normalización con los modelos preentrenados"
    )
    assert float(tf.reduce_max(x)) <= 255.0


def test_preprocess_por_arquitectura_se_aplica(df_imagenes):
    ds = make_dataset(
        df_imagenes, img_size=64, batch_size=8, augment=False,
        preprocess=tf.keras.layers.Rescaling(1.0 / 255),
    )
    x, _ = next(iter(ds))
    assert float(tf.reduce_max(x)) <= 1.0


def test_val_es_determinista_y_train_no(df_imagenes):
    """val/test nunca se barajan ni se augmentan; train sí."""
    val_a = next(iter(make_dataset(df_imagenes, 64, 8, augment=False, preprocess=None)))[0]
    val_b = next(iter(make_dataset(df_imagenes, 64, 8, augment=False, preprocess=None)))[0]
    assert np.allclose(val_a.numpy(), val_b.numpy())

    ds_train = make_dataset(df_imagenes, 64, 8, augment=True, preprocess=None, seed=1)
    tr_a = next(iter(ds_train))[0]
    tr_b = next(iter(ds_train))[0]
    assert not np.allclose(tr_a.numpy(), tr_b.numpy())


def test_cache_no_altera_el_contenido(df_imagenes):
    """Cachear es una optimización de velocidad: el resultado debe ser
    idéntico bit a bit al de no cachear."""
    sin = next(iter(make_dataset(df_imagenes, 64, 8, augment=False,
                                 preprocess=None, cache=False)))[0].numpy()
    con = next(iter(make_dataset(df_imagenes, 64, 8, augment=False,
                                 preprocess=None, cache=True)))[0].numpy()
    assert np.array_equal(sin, con)
