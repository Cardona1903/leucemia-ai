# Paper — Proyecto final de Deep Learning

Artículo en LaTeX, formato IEEE a doble columna. **6 páginas** compiladas
(el límite de la guía es 4–6).

## Archivos

| Archivo | Qué es |
|---|---|
| `leucemia_ai.tex` | El artículo completo |
| `curvas_auc.png` | Fig. 1 — curvas de aprendizaje de los cuatro experimentos |
| `roc_externo.png` | Fig. 2 — curvas ROC sobre la cohorte externa |

## Cómo compilarlo en Overleaf

1. En Overleaf: *New Project → Upload Project*, y sube los tres archivos
   (o arrástralos a un proyecto en blanco).
2. Compilador: **pdfLaTeX** (*Menu → Compiler*). No requiere `bibtex`: la
   bibliografía está incrustada con `thebibliography`.
3. Compila dos veces, para que se resuelvan las referencias cruzadas a
   tablas y figuras.

Overleaf ya trae `IEEEtran.cls` y los paquetes de español; no hay que
instalar nada.

## Antes de entregar

- [ ] **Completar la afiliación.** En `\author` hay un marcador
      `<<Programa / Universidad>>` que aparece impreso en la primera página.
- [ ] Revisar que el título y el resumen reflejen lo que vas a sustentar.
- [ ] Si necesitas bajar de 6 a 5 páginas, lo más prescindible es la
      subsección *Normalización dependiente de la arquitectura* (es un detalle
      de implementación) y parte de la *Discusión*.

## Verificación realizada

El cuerpo del documento se compiló con una clase sustituta (este entorno no
tiene `IEEEtran.cls` instalada) y el resultado fue: **0 errores**,
**0 cajas desbordadas** y **0 referencias sin resolver**. En IEEEtran el
texto queda algo más compacto que en esa prueba.

## Cifras que contiene

Todas provienen de los cuadernos ejecutados y están en
`Drive/Leucemia-AI/resultados/`:

- `resultados.csv` — test interno de los cuatro modelos
- `tabla_test_externo.csv` — cohorte externa
- `tabla_interno_vs_externo.csv` — la caída entre ambos

Las cifras de la literatura provienen de Albzour (2026), arXiv:2606.24944,
Tablas 4 y 5, verificadas contra el artículo original.
