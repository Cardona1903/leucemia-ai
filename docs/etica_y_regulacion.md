# Ética y regulación — Leucemia-AI

Este documento registra el manejo de datos sensibles, el marco normativo
aplicable y los límites de uso del modelo. Se mantiene junto al código porque
una afirmación sobre el desempeño de un modelo médico no es separable de las
condiciones en que puede usarse.

---

## 1. Origen y licencia de los datos

| | |
|---|---|
| Conjunto | **C-NMC 2019** (*Classification of Normal vs Malignant Cells*) |
| Alojamiento | The Cancer Imaging Archive (TCIA) |
| Licencia | **CC BY 3.0** — uso permitido con atribución |
| Volumen | 15.114 imágenes BMP: 10.661 de entrenamiento (73 pacientes), 1.867 de validación (28 pacientes), 2.586 de prueba final |
| Adquisición | Frotis de sangre periférica, microscopía óptica, segmentación celular previa por los autores del conjunto |

**No se emplearon datos de pacientes propios, ni de ninguna institución de
salud colombiana.** Todo el trabajo se hizo sobre un conjunto público,
anonimizado en origen y publicado para investigación.

Atribución requerida por la licencia: el conjunto es obra de Gupta y Gupta
(2019), y la referencia completa está en la bibliografía del artículo.

## 2. Anonimización

Las imágenes vienen identificadas por un código de sujeto (`UID_11_...`,
`UID_H31_...`) que no permite reidentificar a ninguna persona: no hay nombre,
fecha de nacimiento, documento, institución ni fecha de adquisición.

Un detalle del diseño del conjunto que vale la pena registrar: **los archivos
de los dos conjuntos de prueba se renombraron a `1.bmp`, `2.bmp`, …
eliminando incluso el código de sujeto.** Es una medida deliberada de los
autores para que el código de paciente no pueda usarse como atajo durante la
competencia. En este trabajo esos códigos se recuperaron únicamente para el
conjunto de validación, a partir del archivo de etiquetas que TCIA publica
con él, y sirvieron para un solo propósito: **verificar que los 28 pacientes
de la cohorte externa no estuvieran entre los 73 de entrenamiento.** Esa
verificación está ejecutada en el cuaderno `03_test_externo`.

## 3. Marco normativo

### Ley 1581 de 2012 (Colombia) — protección de datos personales

La ley regula el tratamiento de datos personales, y clasifica los datos de
salud como **datos sensibles**, cuyo tratamiento exige autorización expresa
del titular.

**Este proyecto no trata datos personales**, porque las imágenes no son
atribuibles a una persona identificada o identificable. Por tanto la ley no
le impone obligaciones directas. Se registra aquí porque **sí aplicaría de
inmediato** en el escenario siguiente: cualquier validación con imágenes de
pacientes de una institución colombiana requeriría autorización informada del
titular o de su representante legal, aval del comité de ética de la
institución, finalidad declarada, y un responsable del tratamiento
identificado.

### INVIMA — dispositivos médicos

En Colombia, un software destinado a diagnóstico se considera **dispositivo
médico** y requiere registro sanitario ante el INVIMA antes de usarse con
fines asistenciales (Decreto 4725 de 2005 y normas que lo modifican).

**Este trabajo no tiene registro sanitario, no lo ha solicitado y no está
destinado a uso asistencial.** Es un estudio metodológico de generalización
entre cohortes.

### Comité de ética

No se requirió aval de comité de ética porque no hubo intervención, ni
recolección de datos, ni acceso a información de pacientes: se trabajó
exclusivamente sobre un conjunto público anonimizado. Un trabajo posterior
que use imágenes de una institución sí lo requeriría antes de cualquier
acceso a los datos.

## 4. Límites de uso, declarados explícitamente

> **Este modelo no es una herramienta diagnóstica y no debe usarse como tal.**

Los resultados del proyecto sustentan esa frase con números propios, no con
una fórmula de cortesía:

- El mejor modelo alcanza **0,913 de ROC-AUC** en validación con partición
  disjunta por paciente, pero **0,753** sobre 28 pacientes de otra cohorte.
  Una diferencia de 0,160 medida con los mismos pesos.
- En esa cohorte externa, con el umbral elegido en validación, la
  **especificidad cae a 0,286**: el modelo marcaría como sospechosos a
  aproximadamente 71 de cada 100 niños sanos.
- El fallo es **sistemático por paciente**, no ruido: los pacientes con ALL se
  clasifican bien casi en su totalidad y los sanos mal casi en su totalidad.
- El modelo está **sobreconfiado**: promete probabilidades muy por encima de
  la prevalencia real, de modo que su número no puede leerse como una
  probabilidad clínica.

La consecuencia práctica no es menor y conviene decirla sin suavizarla: una
herramienta con esa especificidad genera tantas alarmas falsas que el personal
clínico dejaría de atenderla en pocas semanas, y el daño de un cribado que se
desactiva es peor que el de no tenerlo.

## 5. Riesgos considerados

| Riesgo | Cómo se aborda en este trabajo |
|---|---|
| Sobreestimar el desempeño por fuga de información | Partición disjunta por paciente, verificada con pruebas automáticas, y el experimento controlado que cuantifica el efecto |
| Sobreestimar el desempeño por no cambiar de cohorte | Cohorte externa de 28 pacientes reservada desde el primer día y tocada una sola vez por modelo |
| Elegir el umbral mirando el resultado final | El umbral se elige siempre en validación; el conjunto externo nunca participa en ninguna decisión |
| Falsos negativos (no detectar leucemia) | Se reportan en todas las tablas, y el punto de operación se fija priorizando sensibilidad |
| Atajos del conjunto (tono de la tinción en lugar de morfología) | Un control clásico — regresión logística sobre histogramas de color — mide cuánta señal hay en el color solo |
| Presentar el modelo como más maduro de lo que es | Declaración explícita de límites en el artículo, el README y este documento |

## 6. Qué haría falta antes de cualquier uso real

1. Recalibrar las probabilidades sobre un conjunto etiquetado de la
   institución de destino, y volver a fijar el punto de operación allí.
2. Validar en varias cohortes independientes, no en una.
3. Validación prospectiva con hematólogos, midiendo el efecto sobre su
   decisión y no solo la métrica del modelo.
4. Aval de comité de ética y consentimiento informado para los datos de esa
   institución.
5. Registro sanitario ante el INVIMA si la finalidad es diagnóstica.
6. Un plan de monitoreo posterior: el desplazamiento entre cohortes que este
   trabajo mide no es un defecto que se arregle una vez, es un fenómeno que
   vuelve cada vez que cambia el laboratorio, el microscopio o el protocolo
   de tinción.
