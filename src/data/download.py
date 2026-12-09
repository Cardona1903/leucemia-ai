"""Descarga reproducible del dataset C-NMC 2019 vía el mirror de Kaggle.

Fuente CANÓNICA y citable: The Cancer Imaging Archive (TCIA), colección
"C_NMC_2019: ALL Challenge dataset of ISBI 2019", licencia CC BY 3.0
(https://www.cancerimagingarchive.net/collection/c-nmc-2019/). El mirror de
Kaggle es solo el medio práctico de descarga dentro de Google Colab; ver
data/README.md para la cita completa.

Este script SOLO descarga, descomprime y verifica integridad (conteo de
imágenes por fold/clase contra los totales oficiales de TCIA). NO aplica
ninguna transformación de imagen (resize, normalización, augmentación,
splits) — eso corresponde a src/data/preprocessing.py (Prompt 3).

Requiere credenciales de Kaggle disponibles como variables de entorno
KAGGLE_USERNAME y KAGGLE_KEY (ver notebooks/01_exploracion.ipynb para el
patrón recomendado con Colab Secrets). Nunca subir kaggle.json ni tokens
a git.

Uso:
    python -m src.data.download --dest ./data/raw
    python -m src.data.download --dataset-slug otro/usuario-mirror --dest /content/data/raw
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

DEFAULT_DATASET_SLUG = "andrewmvd/leukemia-classification"

# Conteos oficiales publicados por TCIA para la colección C-NMC 2019.
OFFICIAL_COUNTS = {
    "training_data": {"total": 10661, "all": 7272, "hem": 3389},
    "validation_data": {"total": 1867},
    "testing_data": {"total": 2586},
}

IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def get_default_dest() -> str:
    return os.environ.get("DATA_RAW_DIR", "./data/raw")


def download_dataset(dataset_slug: str, dest: Path) -> None:
    """Descarga y descomprime `dataset_slug` desde Kaggle hacia `dest`.

    Requiere la librería `kaggle` instalada y credenciales configuradas
    (KAGGLE_USERNAME / KAGGLE_KEY como variables de entorno, o ~/.kaggle/kaggle.json).
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    dest.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()

    print(f"Descargando dataset '{dataset_slug}' hacia '{dest}' ...")
    api.dataset_download_files(dataset_slug, path=str(dest), unzip=True, quiet=False)
    print("Descarga y descompresión completas.")


def _subset_key(relative_parts: tuple[str, ...]) -> str:
    """Identifica a cuál subconjunto oficial pertenece una ruta.

    No sirve tomar simplemente el primer nivel: el mirror de Kaggle envuelve
    todo dentro de una carpeta `C-NMC_Leukemia/`, así que el primer nivel es
    siempre el mismo para las 15.114 imágenes y la verificación contra TCIA
    no encontraría nunca `training_data`, `validation_data` ni `testing_data`.
    Aquí se busca el nombre del subconjunto en cualquier nivel de la ruta.
    """
    for parte in relative_parts:
        if parte.lower() in OFFICIAL_COUNTS:
            return parte.lower()
    return relative_parts[0] if relative_parts else "(raíz)"


def count_images_by_fold_and_class(root: Path) -> dict[str, dict[str, int]]:
    """Recorre `root` recursivamente y cuenta imágenes agrupadas por
    subconjunto oficial y por subcarpeta de clase.

    No asume una estructura fija: si el mirror organiza las carpetas de
    forma distinta a la esperada, cae de vuelta al primer nivel de la ruta,
    para que la tabla impresa refleje la estructura real.
    """
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    if not root.exists():
        return counts

    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            relative_parts = path.relative_to(root).parts
            fold_key = _subset_key(relative_parts)
            class_key = relative_parts[-2] if len(relative_parts) >= 2 else "(sin subcarpeta)"
            counts[fold_key][class_key] += 1

    return counts


def print_structure(root: Path, max_depth: int = 3) -> None:
    """Imprime la estructura real de carpetas encontrada bajo `root`,
    útil cuando el mirror no coincide con la estructura esperada.
    """
    print(f"\nEstructura real encontrada bajo '{root}':")
    if not root.exists():
        print("  (la ruta no existe)")
        return

    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        relative = path.relative_to(root)
        depth = len(relative.parts)
        if depth > max_depth:
            continue
        print("  " + "  " * (depth - 1) + relative.name + "/")


def print_counts_table(counts: dict[str, dict[str, int]]) -> None:
    print("\nConteo de imágenes por carpeta (fold) y subcarpeta (clase):")
    print(f"{'fold':<25}{'clase':<15}{'conteo':>10}")
    print("-" * 50)

    grand_total = 0
    for fold_key in sorted(counts):
        for class_key in sorted(counts[fold_key]):
            n = counts[fold_key][class_key]
            grand_total += n
            print(f"{fold_key:<25}{class_key:<15}{n:>10}")

    print("-" * 50)
    print(f"{'TOTAL':<40}{grand_total:>10}")


def verify_against_official_counts(counts: dict[str, dict[str, int]]) -> None:
    """Compara los conteos encontrados contra los totales oficiales de TCIA
    y advierte (sin fallar) si no coinciden.
    """
    print("\nVerificación contra conteos oficiales de TCIA:")

    found_totals: dict[str, int] = {
        fold_key: sum(class_counts.values()) for fold_key, class_counts in counts.items()
    }

    for expected_key, expected in OFFICIAL_COUNTS.items():
        match = next(
            (fold_key for fold_key in found_totals if expected_key in fold_key.lower()),
            None,
        )
        if match is None:
            print(
                f"  ADVERTENCIA: no se encontró una carpeta correspondiente a "
                f"'{expected_key}' (esperado: {expected['total']} imágenes)."
            )
            continue

        found_total = found_totals[match]
        status = "OK" if found_total == expected["total"] else "ADVERTENCIA: NO COINCIDE"
        print(
            f"  {expected_key:<18} esperado={expected['total']:<8} "
            f"encontrado={found_total:<8} [{status}]"
        )

        if "all" in expected and "hem" in expected:
            found_all = counts.get(match, {}).get("all", 0)
            found_hem = counts.get(match, {}).get("hem", 0)
            print(
                f"    └─ ALL: esperado={expected['all']}, encontrado={found_all} | "
                f"Hem: esperado={expected['hem']}, encontrado={found_hem}"
            )


def verify_dataset(dest: Path) -> None:
    counts = count_images_by_fold_and_class(dest)

    if not counts:
        print(f"\nNo se encontraron imágenes bajo '{dest}'.")
        print_structure(dest)
        return

    print_counts_table(counts)
    verify_against_official_counts(counts)
    print_structure(dest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Descarga el dataset C-NMC 2019 desde un mirror de Kaggle y "
            "verifica su integridad (conteo de imágenes). Fuente canónica "
            "citable: TCIA (CC BY 3.0), ver data/README.md."
        )
    )
    parser.add_argument(
        "--dataset-slug",
        default=DEFAULT_DATASET_SLUG,
        help=f"Slug del dataset en Kaggle (default: '{DEFAULT_DATASET_SLUG}').",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help=(
            "Carpeta destino de la descarga. Default: variable de entorno "
            "DATA_RAW_DIR, o './data/raw' si no está definida."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dest_path = Path(args.dest or get_default_dest())

    download_dataset(args.dataset_slug, dest_path)
    verify_dataset(dest_path)
