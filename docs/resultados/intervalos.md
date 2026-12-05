# Intervalos de predicción y pedido por cuantil

Intervalos del 80 % y del 95 % para `lightgbm_quantile` (LightGBM cuantílico, mismas features y orígenes que `lightgbm_direct`) frente a `empirical_quantile` (cuantil empírico de los últimos 56 días con real), con calibración conformal CQR, y coste en € de pedir el cuantil de coste óptimo. Se genera a partir de `quantile_predictions.parquet`, `predictions.parquet` y `sales_daily` en solo lectura; no reentrena modelos. No se edita a mano.

- Fecha de generación: 2026-12-05
- Para regenerarlo: `uv run python -m demandcast.evaluation.informe_intervalos`. Si faltan resultados, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_cuantiles`.
- Observaciones evaluadas por ventana: W1 85.360, W2 85.372, W3 85.372, W4 85.372

## Cuantiles y posproceso

Se entrenan 7 cuantiles por origen. Intervalos: 80,0 % = (0,100; 0,900), 95,0 % = (0,025; 0,975). Cuantil de pedido de cada categoría: el cociente crítico del vendedor de periódicos, τ = margen / (margen + tasa de sobrestock), calculado a partir de los supuestos C1-C2 (`coste.py`, supuestos, no datos de Walmart):

| Categoría | Margen de rotura (C1) | Tasa de sobrestock (C2) | τ de pedido |
| :--- | ---: | ---: | ---: |
| FOODS | 30,0 % | 10,0 % | 0,750 |
| HOUSEHOLD | 35,0 % | 3,0 % | 0,921 |
| HOBBIES | 40,0 % | 3,0 % | 0,930 |

Posproceso, en este orden: (1) recorte a ≥ 0 y reordenación de los cuantiles de cada fila para que no se crucen; (2) calibración CQR por categoría sobre los valores CONTINUOS (la cifra principal de los intervalos); (3) enteros, después de calibrar: el intervalo "operativo" es floor/ceil del intervalo calibrado, y el pedido se redondea con la regla (`ceil` o al entero más cercano, `floor(x + 0,5)`) de menor coste C3 en la ventana de calibración W0, nunca en las evaluadas.

Calibración: cada ventana se calibra con las previsiones de la ventana anterior (W1 con W0, W2 con W1, W3 con W2, W4 con W3), cuyos reales caen en o antes del origen de la ventana evaluada. W0 solo calibra W1: no es de evaluación. Para un intervalo, E = max(lo − y, y − hi) y Q̂ es el ⌈(n+1)(1−α)⌉-ésimo menor E de la categoría; el intervalo pasa a [lo − Q̂, hi + Q̂] (con recorte a ≥ 0; si queda lo > hi, ambos valen el punto medio, sin redondear). Para el pedido, E = y − q, Q̂ es el ⌈(n+1)τ⌉-ésimo menor E y el pedido es max(q + Q̂, 0) antes de redondear.

Aviso: CQR supone intercambiabilidad, que en series temporales no se cumple. Aquí es una corrección empírica, y por eso la cobertura se mide fuera de la calibración (en la ventana evaluada).

## Cobertura y ancho

Cobertura = proporción de reales con lo ≤ y ≤ hi (extremos incluidos); ancho = media de hi − lo. Media de las cuatro ventanas (D4).

| Modelo | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | 80,0 % | 87,2 % | 87,2 % | 3,116 | 3,116 |
| lightgbm_quantile | 95,0 % | 96,3 % | 96,3 % | 4,890 | 4,890 |
| empirical_quantile | 80,0 % | 90,8 % | 90,8 % | 2,988 | 2,988 |
| empirical_quantile | 95,0 % | 96,3 % | 96,8 % | 4,731 | 4,983 |

Por ventana:

| Modelo | Nivel | Ventana | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | 80,0 % | W1 | 87,2 % | 87,2 % | 2,990 | 2,990 |
| lightgbm_quantile | 80,0 % | W2 | 87,5 % | 87,5 % | 3,122 | 3,122 |
| lightgbm_quantile | 80,0 % | W3 | 88,1 % | 88,1 % | 3,172 | 3,172 |
| lightgbm_quantile | 80,0 % | W4 | 86,0 % | 86,0 % | 3,180 | 3,180 |
| lightgbm_quantile | 95,0 % | W1 | 96,1 % | 96,1 % | 4,726 | 4,726 |
| lightgbm_quantile | 95,0 % | W2 | 96,4 % | 96,4 % | 4,861 | 4,861 |
| lightgbm_quantile | 95,0 % | W3 | 96,8 % | 96,8 % | 5,013 | 5,013 |
| lightgbm_quantile | 95,0 % | W4 | 95,8 % | 95,8 % | 4,960 | 4,960 |
| empirical_quantile | 80,0 % | W1 | 91,6 % | 91,6 % | 2,943 | 2,943 |
| empirical_quantile | 80,0 % | W2 | 90,9 % | 90,9 % | 2,946 | 2,946 |
| empirical_quantile | 80,0 % | W3 | 91,0 % | 91,0 % | 3,014 | 3,014 |
| empirical_quantile | 80,0 % | W4 | 89,6 % | 89,6 % | 3,050 | 3,050 |
| empirical_quantile | 95,0 % | W1 | 96,7 % | 97,6 % | 4,667 | 5,168 |
| empirical_quantile | 95,0 % | W2 | 96,2 % | 96,2 % | 4,652 | 4,652 |
| empirical_quantile | 95,0 % | W3 | 96,5 % | 97,5 % | 4,765 | 5,274 |
| empirical_quantile | 95,0 % | W4 | 95,8 % | 95,8 % | 4,838 | 4,838 |

### Intervalos enteros operativos

Floor del límite inferior y ceil del superior del intervalo ya calibrado (media de las cuatro ventanas). Cubren más que el nominal: con demanda discreta y muchos ceros, redondear hacia fuera añade cobertura.

| Modelo | Nivel | Cobertura continua (con CQR) | Cobertura operativa (entera) | Ancho continuo (con CQR) | Ancho operativo (entero) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | 80,0 % | 87,2 % | 95,4 % | 3,116 | 3,657 |
| lightgbm_quantile | 95,0 % | 96,3 % | 98,5 % | 4,890 | 5,404 |
| empirical_quantile | 80,0 % | 90,8 % | 90,8 % | 2,988 | 2,988 |
| empirical_quantile | 95,0 % | 96,8 % | 96,8 % | 4,983 | 4,983 |

Intervalos con lo > hi que hubo que corregir tras CQR y filas con cuantiles cruzados antes de reordenar (tras reordenar no queda ninguno):

| Modelo | Ventana | lo > hi corregidos (80 %) | lo > hi corregidos (95 %) | Filas con cuantiles cruzados (antes de reordenar) | Filas previstas |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | W1 | 0 | 0 | 37.461 | 85.372 |
| lightgbm_quantile | W2 | 0 | 0 | 34.609 | 85.372 |
| lightgbm_quantile | W3 | 0 | 0 | 30.561 | 85.372 |
| lightgbm_quantile | W4 | 0 | 0 | 28.152 | 85.372 |
| empirical_quantile | W1 | 0 | 0 | 0 | 85.372 |
| empirical_quantile | W2 | 0 | 0 | 0 | 85.372 |
| empirical_quantile | W3 | 0 | 0 | 0 | 85.372 |
| empirical_quantile | W4 | 0 | 0 | 0 | 85.372 |

Q̂ de cada calibración:

| Modelo | Ventana | Calibración | Categoría | Q̂ | n calibración |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | W1 | intervalo 80,0 % | FOODS | 0 | 40.196 |
| lightgbm_quantile | W1 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W1 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W1 | intervalo 95,0 % | FOODS | 0 | 40.196 |
| lightgbm_quantile | W1 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W1 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W1 | pedido τ = 0,750 | FOODS | 0 | 40.196 |
| lightgbm_quantile | W1 | pedido τ = 0,930 | HOBBIES | -1,2e-05 | 15.820 |
| lightgbm_quantile | W1 | pedido τ = 0,921 | HOUSEHOLD | 0,032 | 29.316 |
| lightgbm_quantile | W2 | intervalo 80,0 % | FOODS | 0 | 40.224 |
| lightgbm_quantile | W2 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W2 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W2 | intervalo 95,0 % | FOODS | 0 | 40.224 |
| lightgbm_quantile | W2 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W2 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W2 | pedido τ = 0,750 | FOODS | 0 | 40.224 |
| lightgbm_quantile | W2 | pedido τ = 0,930 | HOBBIES | 0,006 | 15.820 |
| lightgbm_quantile | W2 | pedido τ = 0,921 | HOUSEHOLD | 0,011 | 29.316 |
| lightgbm_quantile | W3 | intervalo 80,0 % | FOODS | 0 | 40.236 |
| lightgbm_quantile | W3 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W3 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W3 | intervalo 95,0 % | FOODS | 0 | 40.236 |
| lightgbm_quantile | W3 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W3 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W3 | pedido τ = 0,750 | FOODS | 0 | 40.236 |
| lightgbm_quantile | W3 | pedido τ = 0,930 | HOBBIES | -0,005 | 15.820 |
| lightgbm_quantile | W3 | pedido τ = 0,921 | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W4 | intervalo 80,0 % | FOODS | 0 | 40.236 |
| lightgbm_quantile | W4 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W4 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W4 | intervalo 95,0 % | FOODS | 0 | 40.236 |
| lightgbm_quantile | W4 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| lightgbm_quantile | W4 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| lightgbm_quantile | W4 | pedido τ = 0,750 | FOODS | 0 | 40.236 |
| lightgbm_quantile | W4 | pedido τ = 0,930 | HOBBIES | -0,011 | 15.820 |
| lightgbm_quantile | W4 | pedido τ = 0,921 | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W1 | intervalo 80,0 % | FOODS | 0 | 40.196 |
| empirical_quantile | W1 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W1 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W1 | intervalo 95,0 % | FOODS | 1,000 | 40.196 |
| empirical_quantile | W1 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W1 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W1 | pedido τ = 0,750 | FOODS | 0 | 40.196 |
| empirical_quantile | W1 | pedido τ = 0,930 | HOBBIES | 0 | 15.820 |
| empirical_quantile | W1 | pedido τ = 0,921 | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W2 | intervalo 80,0 % | FOODS | 0 | 40.224 |
| empirical_quantile | W2 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W2 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W2 | intervalo 95,0 % | FOODS | 0 | 40.224 |
| empirical_quantile | W2 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W2 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W2 | pedido τ = 0,750 | FOODS | 0 | 40.224 |
| empirical_quantile | W2 | pedido τ = 0,930 | HOBBIES | 0 | 15.820 |
| empirical_quantile | W2 | pedido τ = 0,921 | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W3 | intervalo 80,0 % | FOODS | 0 | 40.236 |
| empirical_quantile | W3 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W3 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W3 | intervalo 95,0 % | FOODS | 1,000 | 40.236 |
| empirical_quantile | W3 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W3 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W3 | pedido τ = 0,750 | FOODS | 0 | 40.236 |
| empirical_quantile | W3 | pedido τ = 0,930 | HOBBIES | 0 | 15.820 |
| empirical_quantile | W3 | pedido τ = 0,921 | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W4 | intervalo 80,0 % | FOODS | 0 | 40.236 |
| empirical_quantile | W4 | intervalo 80,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W4 | intervalo 80,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W4 | intervalo 95,0 % | FOODS | 0 | 40.236 |
| empirical_quantile | W4 | intervalo 95,0 % | HOBBIES | 0 | 15.820 |
| empirical_quantile | W4 | intervalo 95,0 % | HOUSEHOLD | 0 | 29.316 |
| empirical_quantile | W4 | pedido τ = 0,750 | FOODS | 0 | 40.236 |
| empirical_quantile | W4 | pedido τ = 0,930 | HOBBIES | 0 | 15.820 |
| empirical_quantile | W4 | pedido τ = 0,921 | HOUSEHOLD | 0 | 29.316 |

## Cobertura de `lightgbm_quantile` por grupo

Media de las cuatro ventanas, sin y con CQR.

Por categoría:

| Categoría | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FOODS | 80,0 % | 85,9 % | 85,9 % | 4,073 | 4,073 |
| FOODS | 95,0 % | 95,8 % | 95,8 % | 6,262 | 6,262 |
| HOBBIES | 80,0 % | 88,2 % | 88,2 % | 2,458 | 2,458 |
| HOBBIES | 95,0 % | 96,7 % | 96,7 % | 4,237 | 4,237 |
| HOUSEHOLD | 80,0 % | 88,3 % | 88,3 % | 2,158 | 2,158 |
| HOUSEHOLD | 95,0 % | 96,7 % | 96,7 % | 3,359 | 3,359 |

Por clase de demanda (`sql/20`):

| Clase | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| erratic | 80,0 % | 81,4 % | 81,4 % | 9,220 | 9,220 |
| erratic | 95,0 % | 95,4 % | 95,4 % | 14,601 | 14,601 |
| intermittent | 80,0 % | 88,2 % | 88,2 % | 2,087 | 2,087 |
| intermittent | 95,0 % | 96,5 % | 96,5 % | 3,270 | 3,270 |
| lumpy | 80,0 % | 85,7 % | 85,7 % | 4,001 | 4,001 |
| lumpy | 95,0 % | 95,9 % | 95,9 % | 6,951 | 6,951 |
| sin_clase | 80,0 % | 83,5 % | 83,5 % | 2,590 | 2,590 |
| sin_clase | 95,0 % | 94,0 % | 94,0 % | 3,959 | 3,959 |
| smooth | 80,0 % | 82,9 % | 82,9 % | 8,602 | 8,602 |
| smooth | 95,0 % | 95,5 % | 95,5 % | 11,963 | 11,963 |

Masa en 0: el 53,6 % de los reales evaluados son 0. Si P(y = 0) > 0,10, el cuantil 0,10 es 0 y todos los ceros caen dentro del intervalo (lo = 0), por lo que el intervalo del 80 % cubre 87,2 %, por encima del nominal, y CQR no puede estrecharlo sin dejar fuera ceros (Q̂ ≈ 0). La sobrecobertura no es un fallo de calibración sino de la discretización de una demanda con mucha masa en 0; cuanto menos ceros tiene una clase, más se acerca al nominal:

| Clase | Reales = 0 | Cobertura del 80 % (con CQR) |
| :--- | ---: | ---: |
| erratic | 21,4 % | 81,4 % |
| intermittent | 60,1 % | 88,2 % |
| lumpy | 49,7 % | 85,7 % |
| sin_clase | 40,4 % | 83,5 % |
| smooth | 13,2 % | 82,9 % |

Por semana del horizonte:

| Semana | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| h 1-7 | 80,0 % | 88,2 % | 88,2 % | 3,122 | 3,122 |
| h 1-7 | 95,0 % | 96,8 % | 96,8 % | 4,922 | 4,922 |
| h 8-14 | 80,0 % | 87,0 % | 87,0 % | 3,133 | 3,133 |
| h 8-14 | 95,0 % | 96,0 % | 96,0 % | 4,897 | 4,897 |
| h 15-21 | 80,0 % | 86,9 % | 86,9 % | 3,118 | 3,118 |
| h 15-21 | 95,0 % | 96,2 % | 96,2 % | 4,879 | 4,879 |
| h 22-28 | 80,0 % | 86,6 % | 86,6 % | 3,091 | 3,091 |
| h 22-28 | 95,0 % | 96,1 % | 96,1 % | 4,860 | 4,860 |

## Pinball por cuantil

Pérdida pinball media (menor es mejor) sobre el cuantil reordenado, antes de redondear y calibrar; mejora = (baseline − modelo) / baseline. Media de las cuatro ventanas.

| Cuantil | lightgbm_quantile | empirical_quantile | Mejora |
| :--- | ---: | ---: | ---: |
| 0,0250 | 0,0372 | 0,0398 | 6,4 % |
| 0,1000 | 0,1445 | 0,1431 | -1,0 % |
| 0,7500 | 0,4969 | 0,5310 | 6,4 % |
| 0,9000 | 0,3321 | 0,3655 | 9,1 % |
| 0,9211 | 0,2901 | 0,3208 | 9,5 % |
| 0,9302 | 0,2691 | 0,2983 | 9,8 % |
| 0,9750 | 0,1411 | 0,1680 | 16,0 % |

## Pedido en €

Regla de redondeo del pedido, elegida con el coste C3 de W0 (previsiones sin calibrar, porque W0 no tiene ventana anterior). La regla se elige por modelo, con el W0 de cada uno: es una propiedad de las salidas de cada modelo y no usa datos de las ventanas evaluadas:

| Modelo | Coste W0 con `ceil` | Coste W0 con redondeo al más cercano | Regla elegida |
| :--- | ---: | ---: | ---: |
| lightgbm_quantile | 44.674 € | 41.543 € | `nearest` |
| empirical_quantile | 45.201 € | 45.201 € | `ceil` |

Coste C3 (`coste.md`) de cinco pedidos: las previsiones de media de la media móvil 28 y de `lightgbm_direct`, el cuantil de pedido de cada categoría sin calibrar y con CQR, y el pedido del baseline empírico con CQR (misma calibración, para comparar a igualdad). Los pedidos cuantílicos van redondeados con la regla de W0; las dos filas "sin redondear" son solo referencia. Coste por ventana de 28 días y media de las cuatro, con el reparto en rotura y sobrestock.

| Modelo | Coste W1 | Coste W2 | Coste W3 | Coste W4 | Coste medio | Rotura (media) | Sobrestock (media) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile pedido + CQR | 43.392 € | 44.186 € | 44.267 € | 47.344 € | 44.797 € | 20.988 € | 23.810 € |
| lightgbm_quantile pedido | 43.383 € | 44.195 € | 44.274 € | 47.342 € | 44.798 € | 21.017 € | 23.782 € |
| lightgbm_quantile pedido (sin redondear) | 43.794 € | 44.707 € | 44.755 € | 47.824 € | 45.270 € | 21.230 € | 24.040 € |
| lightgbm_quantile pedido + CQR (sin redondear) | 43.801 € | 44.713 € | 44.753 € | 47.832 € | 45.275 € | 21.193 € | 24.082 € |
| empirical_quantile pedido + CQR | 46.426 € | 47.575 € | 49.005 € | 52.578 € | 48.896 € | 24.716 € | 24.180 € |
| lightgbm_direct (media) | 63.526 € | 63.279 € | 63.300 € | 68.492 € | 64.649 € | 54.851 € | 9.798 € |
| moving_average_28 (media) | 63.847 € | 64.736 € | 67.615 € | 71.102 € | 66.825 € | 56.706 € | 10.119 € |

### Ahorro frente a `moving_average_28`

Ahorro = coste de la media móvil − coste del pedido (positivo = ahorra); `Anualizado` es una extrapolación simple (× 365/28).

| Modelo | Ahorro W1 | Ahorro W2 | Ahorro W3 | Ahorro W4 | Ahorro medio | Ahorro medio (%) | Ahorra (x/4) | Anualizado |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile pedido + CQR | 20.455 € | 20.550 € | 23.348 € | 23.758 € | 22.028 € | 33,0 % | 4/4 | 287.147 € |
| lightgbm_quantile pedido | 20.464 € | 20.541 € | 23.341 € | 23.760 € | 22.027 € | 33,0 % | 4/4 | 287.133 € |
| lightgbm_quantile pedido (sin redondear) | 20.054 € | 20.029 € | 22.860 € | 23.278 € | 21.555 € | 32,3 % | 4/4 | 280.986 € |
| lightgbm_quantile pedido + CQR (sin redondear) | 20.046 € | 20.023 € | 22.861 € | 23.270 € | 21.550 € | 32,2 % | 4/4 | 280.921 € |
| empirical_quantile pedido + CQR | 17.422 € | 17.162 € | 18.610 € | 18.524 € | 17.929 € | 26,8 % | 4/4 | 233.720 € |
| lightgbm_direct (media) | 321 € | 1.457 € | 4.315 € | 2.610 € | 2.176 € | 3,3 % | 4/4 | 28.364 € |

### Ahorro frente a `lightgbm_direct`

| Modelo | Ahorro W1 | Ahorro W2 | Ahorro W3 | Ahorro W4 | Ahorro medio | Ahorro medio (%) | Ahorra (x/4) | Anualizado |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile pedido + CQR | 20.134 € | 19.093 € | 19.032 € | 21.148 € | 19.852 € | 30,7 % | 4/4 | 258.783 € |
| lightgbm_quantile pedido | 20.143 € | 19.084 € | 19.026 € | 21.150 € | 19.851 € | 30,7 % | 4/4 | 258.769 € |
| lightgbm_quantile pedido (sin redondear) | 19.732 € | 18.572 € | 18.545 € | 20.668 € | 19.379 € | 30,0 % | 4/4 | 252.622 € |
| lightgbm_quantile pedido + CQR (sin redondear) | 19.725 € | 18.566 € | 18.546 € | 20.660 € | 19.374 € | 30,0 % | 4/4 | 252.557 € |
| empirical_quantile pedido + CQR | 17.100 € | 15.705 € | 14.294 € | 15.914 € | 15.753 € | 24,4 % | 4/4 | 205.356 € |
| moving_average_28 (media) | -321 € | -1.457 € | -4.315 € | -2.610 € | -2.176 € | -3,4 % | 0/4 | -28.364 € |

### Por categoría

| Categoría | Modelo | Coste medio | Rotura (media) | Sobrestock (media) |
| :--- | ---: | ---: | ---: | ---: |
| FOODS | lightgbm_quantile pedido + CQR | 28.869 € | 15.323 € | 13.545 € |
| FOODS | lightgbm_quantile pedido | 28.869 € | 15.323 € | 13.545 € |
| FOODS | lightgbm_quantile pedido (sin redondear) | 29.073 € | 15.372 € | 13.701 € |
| FOODS | lightgbm_quantile pedido + CQR (sin redondear) | 29.073 € | 15.372 € | 13.701 € |
| FOODS | empirical_quantile pedido + CQR | 31.334 € | 17.233 € | 14.101 € |
| FOODS | lightgbm_direct (media) | 32.759 € | 25.347 € | 7.412 € |
| FOODS | moving_average_28 (media) | 33.895 € | 26.154 € | 7.741 € |
| HOBBIES | lightgbm_quantile pedido + CQR | 6.106 € | 2.141 € | 3.965 € |
| HOBBIES | lightgbm_quantile pedido | 6.108 € | 2.136 € | 3.972 € |
| HOBBIES | lightgbm_quantile pedido (sin redondear) | 6.206 € | 2.198 € | 4.008 € |
| HOBBIES | lightgbm_quantile pedido + CQR (sin redondear) | 6.208 € | 2.207 € | 4.002 € |
| HOBBIES | empirical_quantile pedido + CQR | 6.431 € | 2.390 € | 4.041 € |
| HOBBIES | lightgbm_direct (media) | 12.580 € | 11.698 € | 882 € |
| HOBBIES | moving_average_28 (media) | 12.858 € | 11.980 € | 879 € |
| HOUSEHOLD | lightgbm_quantile pedido + CQR | 9.823 € | 3.524 € | 6.299 € |
| HOUSEHOLD | lightgbm_quantile pedido | 9.822 € | 3.557 € | 6.265 € |
| HOUSEHOLD | lightgbm_quantile pedido (sin redondear) | 9.991 € | 3.660 € | 6.330 € |
| HOUSEHOLD | lightgbm_quantile pedido + CQR (sin redondear) | 9.994 € | 3.615 € | 6.379 € |
| HOUSEHOLD | empirical_quantile pedido + CQR | 11.131 € | 5.093 € | 6.038 € |
| HOUSEHOLD | lightgbm_direct (media) | 19.310 € | 17.806 € | 1.504 € |
| HOUSEHOLD | moving_average_28 (media) | 20.072 € | 18.572 € | 1.500 € |

## Conclusiones

- Intervalo continuo del 80,0 %: sin calibrar la cobertura es 87,2 % y se pasa; con CQR no cambia (cobertura 87,2 % y ancho 3,116): los Q̂ no desplazan los límites. El intervalo entero operativo cubre 95,4 % con un ancho de 3,657: se pasa del nominal porque con demanda discreta y muchos ceros el floor/ceil añade cobertura.
- Intervalo continuo del 95,0 %: sin calibrar la cobertura es 96,3 % y se pasa; con CQR no cambia (cobertura 96,3 % y ancho 4,890): los Q̂ no desplazan los límites. El intervalo entero operativo cubre 98,5 % con un ancho de 5,404: se pasa del nominal porque con demanda discreta y muchos ceros el floor/ceil añade cobertura.
- Masa en 0: el 53,6 % de los reales son 0, así que el límite inferior del intervalo del 80 % es 0 en esas series y todos los ceros quedan dentro: la sobrecobertura de los intervalos viene de la discretización de una demanda con mucha masa en 0 (más marcada en las clases con más ceros), no de una mala calibración.
- Pinball: `lightgbm_quantile` mejora al baseline empírico en 6 de 7 cuantiles (mejora media 8,1 %): no bate al baseline empírico en todos los cuantiles.
- Pedido en €: el de menor coste medio es `lightgbm_quantile pedido + CQR` con 44.797 € por ventana.
- Pedir el cuantil de cada categoría sin calibrar ahorra 19.851 € por ventana (30,7 %) frente a `lightgbm_direct`; ahorra en 4 de 4 ventanas.
- Pedir el cuantil de cada categoría sin calibrar ahorra 22.027 € por ventana (33,0 %) frente a `moving_average_28`; ahorra en 4 de 4 ventanas.
- Pedir el cuantil de cada categoría con CQR ahorra 19.852 € por ventana (30,7 %) frente a `lightgbm_direct`; ahorra en 4 de 4 ventanas.
- Pedir el cuantil de cada categoría con CQR ahorra 22.028 € por ventana (33,0 %) frente a `moving_average_28`; ahorra en 4 de 4 ventanas.
- Referencia sin redondear del pedido: 45.270 € sin calibrar y 45.275 € con CQR, frente a 44.798 € y 44.797 € con la regla de redondeo elegida en W0.

Las conclusiones dependen de los supuestos de coste C1-C2 y no incluyen contraste estadístico (bootstrap, tarea 4.4).
