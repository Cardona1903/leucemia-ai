# Paper — Proyecto final de Deep Learning

Artículo en LaTeX, formato IEEE a doble columna. **6 páginas** (el límite de la
guía es 4–6).

## Qué subir a Overleaf

Estos cinco archivos, y nada más (708 KB en total):

| Archivo | Qué es |
|---|---|
| `leucemia_ai.tex` | El artículo completo |
| `curvas_auc.png` | Fig. 1 — curvas de aprendizaje de los cuatro experimentos base |
| `roc_externo.png` | Fig. 2 — curvas ROC sobre la cohorte externa |
| `ablacion.png` | Fig. 3 — ablación de color (M1 vs. M2) y caída validación → externa |
| `por_paciente.png` | Fig. 4 — acierto por paciente en la cohorte externa |

`leucemia_ai.pdf` es la compilación local y no hace falta subirla.

## Cómo compilarlo

1. Overleaf: *New Project → Upload Project*, y sube los cinco archivos (o
   arrástralos a un proyecto en blanco).
2. Compilador: **pdfLaTeX** (*Menu → Compiler*). No requiere `bibtex`: la
   bibliografía va incrustada con `thebibliography`.
3. Compila **dos veces**, para resolver las referencias cruzadas.

Overleaf trae `IEEEtran.cls` y los paquetes de español; no hay que instalar nada.

## Antes de entregar

- [ ] **Completar la afiliación.** En `\author` hay un marcador
      `<<Programa / Universidad>>` que se imprime en la primera página.
- [ ] **Verificar el número de páginas.** Si Overleaf mostrara 7, borra la
      subsección marcada en el `.tex` como *VÁLVULA DE ESCAPE* (está en
      Resultados, «Comparación con el estado del arte»); sus cifras se retoman
      en la Discusión, así que no se pierde nada esencial.

## Cómo se verificó

Este entorno no tiene `IEEEtran.cls` —CTAN está bloqueado por el proxy— así que
el cuerpo se compiló con una clase sustituta que replica la geometría de
IEEEtran (dos columnas de 3,5 in, Times 10/11,4, márgenes 0,625/0,75 in).
Resultado: **0 errores**, **0 cajas desbordadas de más de 10 pt**, **0
referencias o citas sin resolver**, **6 páginas**, con la última al ~65 %. Por
eso la casilla de verificación de arriba: la clase real puede dar 6 o 7, y en el
segundo caso la válvula de escape lo resuelve.

## De dónde salen las cifras

Todas provienen de los cinco cuadernos ejecutados y de
`Drive/Leucemia-AI/resultados/`:

| Archivo | Contenido |
|---|---|
| `resultados.csv` | Test interno de los cuatro modelos base |
| `tabla_test_externo.csv` | Cohorte externa |
| `tabla_interno_vs_externo.csv` | La caída entre ambos |
| `resultados_mejorados.csv`, `tabla_ablacion.csv` | Experimento ampliado (M1/M2) |
| `resumen_final.csv`, `por_paciente.csv` | Tabla maestra y desglose por paciente (cuaderno 05) |

Los AUC de M1 y M2 se recalcularon desde las probabilidades crudas
(`probs_*.npy`) y coinciden con los que reporta el cuaderno. Los conteos de
VP/VN/FP/FN del cuaderno 05 reproducen exactamente los del cuaderno 04.

Las cifras de la literatura provienen de Albzour (2026), arXiv:2606.24944,
Tablas 4 y 5, verificadas contra el artículo original.
