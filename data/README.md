# Datos — C-NMC 2019

## Fuente canónica (citar SIEMPRE)
Dataset **C_NMC_2019: ALL Challenge dataset of ISBI 2019**, alojado en
The Cancer Imaging Archive (TCIA). Licencia **CC BY 3.0** — la atribución es
obligatoria.

- Colección TCIA: https://www.cancerimagingarchive.net/collection/c-nmc-2019/
- Política de uso: TCIA Data Usage Policy and Restrictions (revísala y acéptala).

**Cita de datos (obligatoria):**
> Mourya, S., Kant, S., Kumar, P., Gupta, A., & Gupta, R. (2019). ALL Challenge
> dataset of ISBI 2019 (C-NMC 2019) (Version 1) [dataset]. The Cancer Imaging
> Archive. https://doi.org/10.7937/tcia.2019.dc64i46r

**Cita de publicación asociada:**
> Gehlot, S., Gupta, A., & Gupta, R. (2020). SDCT-AuxNetθ: DCT augmented stain
> deconvolutional CNN with auxiliary classifier for cancer diagnosis. Medical
> Image Analysis, 61, 101661. https://doi.org/10.1016/j.media.2020.101661

## Cómo obtener los datos (vía Kaggle, ejecutar en Google Colab)
1. Ten una cuenta de Kaggle. En Kaggle → Settings → API → "Create New API Token"
   se descarga `kaggle.json` (contiene tu usuario y key). NUNCA lo subas a git.
2. En Colab, guarda `KAGGLE_USERNAME` y `KAGGLE_KEY` como Colab Secrets (icono
   de la llave 🔑 en la barra lateral), o sube `kaggle.json` manualmente.
3. Abre `notebooks/01_exploracion.ipynb` en Colab y corre las celdas de descarga,
   o ejecuta: `python -m src.data.download --dest /content/data/raw`
4. Verifica que los conteos impresos coincidan con los conteos oficiales de TCIA
   (ver abajo). Si no coinciden, el mirror puede estar incompleto o cambiado.

Mirror de Kaggle usado por defecto: `andrewmvd/leukemia-classification`.
(La fuente oficial y citable es siempre TCIA; el mirror es solo el medio
práctico de descarga en Colab.)

## Estructura esperada del dataset
```
C-NMC_Leukemia/
├── training_data/
│   ├── fold_0/  { all/  (leucémicas, ALL) , hem/  (normales, Hem) }
│   ├── fold_1/  { all/ , hem/ }
│   └── fold_2/  { all/ , hem/ }
├── validation_data/   # preliminary test, con CSV de etiquetas
└── testing_data/      # final test, SIN etiquetas públicas
```
(Verifica los nombres reales tras la descarga; pueden variar según el mirror.)

## Conteos oficiales (verificados sobre la descarga real el 2026-12-08)
- Entrenamiento: 10,661 imágenes — **ALL = 7,272**, **Hem/normal = 3,389**.
  73 sujetos: 47 ALL + 26 Hem.
- Test preliminar (validation): 1,867 imágenes, 28 sujetos. **Con** etiquetas, en
  `validation_data/C-NMC_test_prelim_phase_data_labels.csv`.
- Test final: 2,586 imágenes, 17 sujetos. **Sin** etiquetas públicas.
- Total: 118 sujetos, **15,114 imágenes**.

> **Corrección.** Una versión anterior de este archivo decía 15,135 imágenes en
> total. El número correcto es **15,114** = 10,661 + 1,867 + 2,586. Los cuatro
> subtotales coinciden exactamente con TCIA; el total estaba mal transcrito. El
> conteo de 118 sujetos sí es correcto (73 + 28 + 17).

> **Estructura real del mirror de Kaggle.** Todo viene envuelto en una carpeta
> `C-NMC_Leukemia/`, y los conjuntos de test están en subcarpetas con nombre
> propio (`C-NMC_test_prelim_phase_data`, `C-NMC_test_final_phase_data`). Sus
> imágenes se llaman `1.bmp`, `2.bmp`… **sin identificador de paciente**: el reto
> las anonimiza a propósito. Solo `training_data` permite agrupar por sujeto.
> Descomprimido ocupa **10,42 GB**; el ZIP son 0,91 GB.

## Notas críticas de ML (leer antes del Prompt 3)
- **Desbalance de clases**: ~2.1:1 (ALL vs Hem). Por esto el accuracy solo
  engaña — se reportan sensibilidad, especificidad, VPP y AUC-ROC.
- **Identidad de sujeto en el nombre del archivo** (ej. `UID_H10_1_1_all.bmp`
  → sujeto H10). Los splits train/val/test del Prompt 3 DEBEN ser
  disjuntos por sujeto, NUNCA por imagen: si las células de un mismo paciente
  caen en train y en val, hay *data leakage* y las métricas mienten. Misma
  lección de la fase de ANN, ahora aplicada a imágenes.
- **El "testing_data" (final phase) NO tiene etiquetas públicas** — no se puede
  usar para calcular métricas supervisadas. Para validación se usa el
  "validation_data" (preliminary test), que sí trae CSV de etiquetas.

## Recordatorio
`data/raw/` y `data/processed/` están en `.gitignore`. NUNCA subir imágenes ni
datos derivados al repositorio.
