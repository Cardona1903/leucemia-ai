# Decisiones técnicas (ADR) — Leucemia-AI

Registro de las decisiones de arquitectura de ML e ingeniería que dieron forma
al proyecto. Cada entrada incluye el contexto, la decisión, lo que se descartó
y lo que costó.

Formato: **Contexto · Decisión · Alternativas · Consecuencias**.

---

## ADR-001 — Partición disjunta por paciente, no por imagen

- **Fecha:** diciembre 2026
- **Contexto:** C-NMC trae entre 9 y 757 imágenes por paciente. Una partición
  aleatoria por imagen reparte las células de un mismo sujeto entre
  entrenamiento y prueba, de modo que el modelo puede memorizar la tinción y
  la iluminación de ese paciente y acertar sin haber aprendido morfología.
- **Decisión:** toda partición se hace agrupando por `subject_id`. Hay una
  prueba automática que falla si un paciente aparece en dos conjuntos.
- **Alternativas:** partición aleatoria por imagen (la más común en la
  literatura del conjunto); validación cruzada estratificada por imagen.
- **Consecuencias:** las métricas bajan respecto a lo que suele reportarse, y
  el modelo compara contra un listón más exigente. El precedente metodológico
  es de Chazal (2004) en señales de ECG; aquí se verifica el mismo principio
  en microscopía. La partición aleatoria **se conservó** como brazo de
  comparación, para medir el efecto en lugar de solo afirmarlo.

## ADR-002 — Reservar una cohorte externa desde el primer día

- **Contexto:** TCIA publica, junto al conjunto de entrenamiento, un conjunto
  de validación de 1.867 imágenes de 28 pacientes distintos, con etiquetas.
- **Decisión:** ese conjunto no se usa para nada hasta que un modelo está
  terminado. Se evalúa una sola vez por modelo y no participa en ninguna
  decisión: ni arquitectura, ni épocas, ni umbral.
- **Alternativas:** fundirlo con el entrenamiento para tener más datos (lo que
  habría subido las métricas internas y destruido la única medición
  interesante del trabajo).
- **Consecuencias:** es lo que permite el hallazgo principal — la caída de
  0,160 de ROC-AUC entre cohortes. Sin esta decisión el proyecto habría
  reportado 0,913 y nada más.

## ADR-003 — El pipeline entrega píxeles en [0, 255]; cada arquitectura normaliza lo suyo

- **Contexto:** EfficientNet normaliza internamente y espera el rango
  [0, 255]. ResNet50 exige `preprocess_input`. Una CNN propia necesita
  `Rescaling(1./255)`. Normalizar dentro del pipeline y otra vez en el modelo
  degrada el desempeño **sin lanzar ningún error**: fue un bug real detectado
  en los talleres del semestre.
- **Decisión:** `make_dataset()` nunca normaliza. Recibe un parámetro
  `preprocess` y la responsabilidad queda del lado del modelo.
- **Alternativas:** normalizar siempre en el pipeline (frágil); una bandera
  booleana por arquitectura (se rompe al añadir la cuarta).
- **Consecuencias:** hay una prueba automática que **falla a propósito** si
  alguien vuelve a meter la normalización dentro del pipeline, porque es un
  error que no deja rastro en los logs.

## ADR-004 — Monitorear `val_auc`, no `val_loss` ni `val_accuracy`

- **Contexto:** el desbalance es 2,15:1. Un modelo que dijera siempre "ALL"
  acertaría el 68,2 % sin aprender nada.
- **Decisión:** `EarlyStopping` y `ReduceLROnPlateau` monitorean `val_auc` en
  modo `max`, con `restore_best_weights=True`. Se compilan además PR-AUC,
  sensibilidad y precisión.
- **Alternativas:** `val_loss` (sensible a la calibración más que al
  ordenamiento); `val_accuracy` (engañosa con desbalance).
- **Consecuencias:** el AUC mide la capacidad de ordenar casos
  independientemente del umbral, que es lo que interesa en un problema
  médico. Costo: el AUC es invariante a transformaciones monótonas, así que
  **no detecta un desplazamiento de calibración** — exactamente el fenómeno
  que apareció en la cohorte externa. Se cubrió midiendo Brier y fiabilidad
  por deciles aparte.

## ADR-005 — En el ajuste fino, BatchNorm congelado y learning rate 100× menor

- **Contexto:** al descongelar un backbone preentrenado, las capas
  BatchNormalization recalculan medias y varianzas con los lotes propios y
  desestabilizan los pesos. Y con el learning rate original, los gradientes
  grandes de la cabeza recién inicializada destruyen el backbone en los
  primeros lotes.
- **Decisión:** `descongelar_desde()` deja las BatchNorm congeladas aunque
  caigan dentro del rango descongelado, y recompila con lr mucho más bajo.
- **Alternativas:** descongelar todo de una vez (el error más común del
  Transfer Learning).
- **Consecuencias:** hay una prueba automática que verifica que no queda
  ninguna BatchNorm entrenable después de descongelar, y que sí se descongeló
  algo — para que la prueba no pueda pasar por no hacer nada.

## ADR-006 — El umbral se elige en validación, nunca en el conjunto de prueba

- **Contexto:** con el umbral por defecto de 0,5 las métricas clínicas de un
  modelo desbalanceado no son representativas, y es tentador buscar el umbral
  que mejor se vea en el resultado final.
- **Decisión:** el punto de operación se fija en validación, priorizando
  sensibilidad, y se aplica tal cual al conjunto externo.
- **Alternativas:** 0,5 fijo; o buscar el umbral óptimo en el externo (que
  sería la misma clase de trampa que el proyecto denuncia).
- **Consecuencias:** la especificidad en la cohorte externa queda baja (0,286)
  y se reporta así. Se verificó además que **ni el umbral óptimo** elegido
  mirando el externo mejora el compromiso más allá de ~0,70/0,68: el problema
  no era el umbral.

## ADR-007 — Reportar los dos modelos de la ablación aunque la hipótesis saliera negativa

- **Contexto:** H3 proponía que perturbar brillo, tono y saturación mejoraría
  la generalización entre laboratorios. El experimento controlado (M1 y M2
  idénticos salvo la aumentación de color) la refutó: M2 quedó peor incluso
  dentro de su propia cohorte.
- **Decisión:** se reportan ambos modelos. Elegir cuál mostrar mirando el
  resultado externo habría sido la misma trampa que el trabajo denuncia.
- **Alternativas:** publicar solo M1 y omitir la ablación.
- **Consecuencias:** un resultado negativo con experimento controlado, que
  además sugiere algo interesante: el tono de la tinción lleva señal
  diagnóstica real en este conjunto y no es solo un atajo.

## ADR-008 — Entrenar con 62 pacientes en lugar de 51, eliminando el test interno

- **Contexto:** el diseño inicial reservaba 11 pacientes para validación y 11
  para un test interno, dejando 51 para entrenar. Pero con 28 pacientes
  externos reales, el test interno no aporta nada que el externo no mida
  mejor.
- **Decisión:** 62 pacientes para entrenamiento, 11 para validación, y la
  evaluación final solo en la cohorte externa.
- **Alternativas:** mantener los tres conjuntos (y desperdiciar 11 pacientes).
- **Consecuencias:** más datos de entrenamiento, y una única fuente de verdad
  para el desempeño final. La decisión se tomó **después** de observar en el
  cuaderno 03 que el brazo entrenado con más pacientes generalizaba mejor.

## ADR-009 — Cachear las imágenes redimensionadas en RAM como uint8

- **Contexto:** decodificar 10.661 BMP de 450×450 en cada época parecía ser el
  cuello de botella.
- **Decisión:** cachear tras el redimensionado, como uint8 (≈1,4 GB) y no como
  float32 (≈5,7 GB, que no cabe en Colab).
- **Alternativas:** convertir a TFRecord (más rápido, pero añade un paso de
  preparación y un formato intermedio que hay que mantener).
- **Consecuencias:** **la optimización no sirvió.** Medido: 2,2 min/época con
  caché frente a 2,0 min/época sin ella. Con el backbone descongelado el
  cuello de botella es la GPU, no la decodificación. Se deja registrado como
  decisión equivocada en lugar de borrarla, porque el aprendizaje es el que
  importa: medir antes de optimizar.

## ADR-010 — Sacar del alcance la capa de producto (API, frontend, despliegue)

- **Contexto:** el proyecto nació con una capa de producto planificada
  (FastAPI, interfaz, despliegue). El proyecto final del curso evalúa
  investigación experimental, no ingeniería de software.
- **Decisión:** el alcance de esta fase es exclusivamente experimental.
  `src/api/` queda como esqueleto documentado y marcado `TODO`, sin
  implementar.
- **Alternativas:** implementar la API y repartir el tiempo entre ambas cosas.
- **Consecuencias:** todo el tiempo disponible se invirtió en diseño
  experimental, reproducibilidad y validación. Un despliegue sería prematuro:
  con especificidad de 0,286 en cohorte externa, no hay nada que desplegar
  todavía.

## ADR-011 — Validar todo con "Restart & Run All"

- **Contexto:** varios bugs del semestre venían de dependencias del estado de
  la sesión: nombres de capa generados automáticamente (`conv2d_2` vs
  `conv2d_1`), variables redefinidas entre celdas, resultados que solo se
  reproducían en el orden en que se habían ejecutado a mano.
- **Decisión:** ningún resultado cuenta si el cuaderno no corre de principio a
  fin desde cero. Los cinco cuadernos de la entrega están ejecutados así.
- **Alternativas:** confiar en el estado de la sesión (más rápido, no
  reproducible).
- **Consecuencias:** 33 pruebas automáticas, semillas fijas y manifiestos de
  partición guardados en disco. Cualquiera puede rehacer los números.
