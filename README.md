# Leucemia-AI

Estudio sobre **fuga de información por paciente y generalización entre cohortes**
en la clasificación de leucemia linfoblástica aguda (ALL) a partir de imágenes de
frotis de sangre periférica.

Proyecto final de Deep Learning · Semillero de Inteligencia Artificial.

---

## La pregunta

> ¿En qué medida la estrategia de partición de datos —aleatoria a nivel de imagen
> frente a disjunta a nivel de paciente— altera las métricas reportadas sobre el
> dataset C-NMC 2019, y cuánto de ese desempeño sobrevive al cambio de cohorte?

El dataset contiene hasta **757 imágenes de un mismo paciente**. Si la partición se
hace barajando imágenes, las células de un paciente quedan repartidas entre
entrenamiento y prueba, y el modelo puede reconocer *al paciente* en lugar de *la
enfermedad*. Este repositorio mide ese efecto y, sobre los mismos modelos, lo compara
con algo que rara vez se reporta junto: qué pasa cuando llegan pacientes de otra
cohorte.

## Resultados principales

| Modelo | Partición | AUC test interno | AUC cohorte externa | Caída |
|---|---|---|---|---|
| CNN desde cero | por paciente | 0,896 | 0,677 | −0,219 |
| EfficientNetB0 | por paciente | 0,910 | 0,740 | −0,171 |
| CNN desde cero | por imagen | 0,932 | 0,709 | −0,224 |
| EfficientNetB0 | por imagen | 0,879 | 0,755 | −0,124 |

**Tres hallazgos:**

1. **La partición aleatoria infló el ROC-AUC de la CNN en +0,037**, una réplica casi
   exacta del +0,039 que Albzour (2026) midió de forma independiente sobre otras
   familias de modelos. En EfficientNetB0 el efecto no fue medible con una sola semilla.

2. **Corregir la partición no basta.** Los cuatro modelos perdieron entre 0,124 y 0,224
   de ROC-AUC frente a pacientes de otra cohorte, incluido el entrenado con el protocolo
   correcto, que sobreestimó su desempeño en 0,171.

3. **El Transfer Learning superó al modelo base**, y su ventaja creció de +0,015 en la
   evaluación interna a +0,063 en la externa, con 140 falsos negativos menos.

Experimentos adicionales (notebook 04) con un protocolo mejorado —62 pacientes de
entrenamiento en vez de 51— y una ablación de aumentación de color: ninguno superó el
resultado anterior, y la perturbación del color **degradó** el desempeño en 0,086 de
AUC. Ambos resultados negativos están documentados.

## Estructura

```
leucemia-ai/
├── notebooks/
│   ├── 01_exploracion.ipynb        Descarga, verificación del dataset y EDA
│   ├── 02_experimentos.ipynb       Matriz 2×2: {CNN, EfficientNetB0} × {dos particiones}
│   ├── 03_test_externo.ipynb       Los 4 modelos sobre una cohorte externa común
│   └── 04_modelo_mejorado.ipynb    Protocolo mejorado + ablación de aumentación de color
├── src/
│   ├── data/
│   │   ├── download.py             Descarga y verificación de integridad del dataset
│   │   └── preprocessing.py        Índice de archivos, particiones y pipeline tf.data
│   ├── models/cnn.py               CNN base y constructores de Transfer Learning
│   └── evaluation/metrics.py       Métricas clínicas, umbrales y gráficas
├── tests/                          33 pruebas unitarias
├── docs/paper/                     Artículo en LaTeX (IEEE) y sus figuras
└── data/                           Vacío en git; ver data/README.md
```

## Reproducir

Los cuadernos están pensados para **Google Colab con GPU**. Cada uno clona este
repositorio, así que no hay que copiar código a mano.

1. Crea en Colab el secret `KAGGLE_API_TOKEN` (icono de la llave 🔑) con tu token de
   Kaggle, y activa "Acceso al notebook".
2. Activa la GPU: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU*.
3. Abre el cuaderno que quieras desde GitHub y ejecútalo completo.

El orden es 01 → 02 → 03 → 04. El 03 y el 04 reutilizan pesos y resultados guardados
por los anteriores.

Para correr las pruebas en local:

```bash
pip install -r requirements.txt
pytest tests/ -q
```

## Decisiones metodológicas que conviene conocer

- **La normalización vive dentro del modelo, no en el canal de datos.** Cada
  arquitectura espera un rango distinto: EfficientNet en Keras normaliza
  internamente y espera `[0, 255]`, mientras que ResNet50 exige su
  `preprocess_input`. Normalizar en el pipeline provoca doble normalización, que
  degrada el desempeño sin lanzar ningún error.
- **El umbral de decisión se elige sobre validación**, nunca mirando el test.
- **El conjunto externo se usa una sola vez por modelo**, y se reportan todos los
  modelos entrenados, no solo el mejor.
- **La partición por paciente se verifica con aserciones** que fallan ruidosamente si
  algún sujeto aparece en dos conjuntos.

## Datos

Dataset **C-NMC 2019**, alojado en The Cancer Imaging Archive bajo licencia CC BY 3.0.
Son datos públicos y anonimizados; no se usaron datos de pacientes propios ni
información identificable. La cita obligatoria y las instrucciones de descarga están
en [`data/README.md`](data/README.md).

> Mourya, S., Kant, S., Kumar, P., Gupta, A., & Gupta, R. (2019). *ALL Challenge
> dataset of ISBI 2019 (C-NMC 2019)*. The Cancer Imaging Archive.
> doi:10.7937/tcia.2019.dc64i46r

## Limitaciones

Todos los experimentos se ejecutaron con **una sola semilla y un único split**. Con 73
pacientes y una distribución de imágenes por paciente que va de 9 a 757, las
diferencias de pocas centésimas de AUC están dentro del ruido esperable. La validación
cruzada a nivel de paciente con varias semillas es el procedimiento adecuado y queda
como trabajo futuro.

**Este repositorio es un trabajo de investigación, no una herramienta clínica.** Ningún
modelo aquí está validado para uso diagnóstico.
