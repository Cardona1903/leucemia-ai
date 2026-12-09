# Paper — Proyecto final de Deep Learning

Artículo en LaTeX, formato IEEE a doble columna. **5 páginas** compiladas
(el límite de la guía es 4–6).

## Archivos

| Archivo | Qué es |
|---|---|
| `leucemia_ai.tex` | El artículo completo |
| `curvas_auc.png` | Fig. 1 — curvas de aprendizaje de los cuatro experimentos base |
| `roc_externo.png` | Fig. 2 — curvas ROC sobre la cohorte externa |
| `ablacion.png` | Fig. 3 — ablación de color (M1 vs. M2) y la caída validación → cohorte externa |

## Cómo compilarlo en Overleaf

1. En Overleaf: *New Project → Upload Project*, y sube los cuatro archivos
   (`.tex` y las tres `.png`), o arrástralos a un proyecto en blanco.
2. Compilador: **pdfLaTeX** (*Menu → Compiler*). No requiere `bibtex`: la
   bibliografía está incrustada con `thebibliography`.
3. Compila **dos veces**, para que se resuelvan las referencias cruzadas a
   tablas y figuras.

Overleaf ya trae `IEEEtran.cls` y los paquetes de español; no hay que
instalar nada.

## Antes de entregar

- [ ] **Completar la afiliación.** En `\author` hay un marcador
      `<<Programa / Universidad>>` que aparece impreso en la primera página.
- [ ] Verificar el número de páginas tras compilar en Overleaf. Si pasara de
      6, lo más prescindible es el último párrafo de la *Discusión*
      («El color no era un atajo…», que ya está resumido en las conclusiones).

## Verificación realizada

Este entorno no tiene `IEEEtran.cls` (CTAN está bloqueado), así que el cuerpo
se compiló con una clase sustituta que replica la geometría de IEEEtran
(dos columnas, 3,5 in por columna, Times 10/11,4). Resultado: **0 errores**,
**0 cajas desbordadas de más de 10 pt**, **0 referencias sin resolver**,
**5 páginas**. La última página queda casi llena, así que en IEEEtran real el
documento puede ocupar 5 o 6 páginas; ambos valores están dentro del límite.

## Cifras que contiene

Todas provienen de los cuadernos ejecutados y están en
`Drive/Leucemia-AI/resultados/`:

- `resultados.csv` — test interno de los cuatro modelos base
- `tabla_test_externo.csv` — cohorte externa
- `tabla_interno_vs_externo.csv` — la caída entre ambos
- `resultados_mejorados.csv`, `tabla_ablacion.csv` — experimento ampliado (M1/M2)

Los valores de AUC de M1 y M2 se recalcularon desde las probabilidades crudas
(`probabilidades_*.npy`) y coinciden con los reportados por el cuaderno.

Las cifras de la literatura provienen de Albzour (2026), arXiv:2606.24944,
Tablas 4 y 5, verificadas contra el artículo original.
