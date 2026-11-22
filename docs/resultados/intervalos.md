# Intervalos de predicción y pedido por cuantil

Intervalos del 80 % y del 95 % para `lightgbm_quantile` (LightGBM cuantílico, mismas features y orígenes que `lightgbm_direct`) frente a `empirical_quantile` (cuantil empírico de los últimos 56 días con real), con calibración conformal CQR, y coste en € de pedir el cuantil de coste óptimo. Se genera a partir de `quantile_predictions.parquet`, `predictions.parquet` y `sales_daily` en solo lectura; no reentrena modelos. No se edita a mano.

- Fecha de generación: 2026-11-22
- Para regenerarlo: `uv run python -m demandcast.evaluation.informe_intervalos`. Si faltan resultados, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_cuantiles`.
- Observaciones evaluadas por ventana: W1 85.360, W2 85.372, W3 85.372, W4 85.372

## Cuantiles y posproceso

Se entrenan 7 cuantiles por origen. Intervalos: 80,0 % = (0,100; 0,900), 95,0 % = (0,025; 0,975). Cuantil de pedido de cada categoría: el cociente crítico del vendedor de periódicos, τ = margen / (margen + tasa de sobrestock), calculado a partir de los supuestos C1-C2 (`coste.py`, supuestos, no datos de Walmart):

| Categoría | Margen de rotura (C1) | Tasa de sobrestock (C2) | τ de pedido |
| :--- | ---: | ---: | ---: |
| FOODS | 30,0 % | 10,0 % | 0,750 |
| HOUSEHOLD | 35,0 % | 3,0 % | 0,921 |
| HOBBIES | 40,0 % | 3,0 % | 0,930 |

Posproceso, en este orden: (1) recorte a ≥ 0 y reordenación de los cuantiles de cada fila para que no se crucen; (2) enteros: límite inferior `floor`, superior `ceil` y pedido `ceil` (con demanda discreta, el pedido óptimo es el menor entero con F(q) ≥ τ); (3) calibración CQR por categoría.

Calibración: cada ventana se calibra con las previsiones de la ventana anterior (W1 con W0, W2 con W1, W3 con W2, W4 con W3), cuyos reales caen en o antes del origen de la ventana evaluada. W0 solo calibra W1: no es de evaluación. Para un intervalo, E = max(lo − y, y − hi) y Q̂ es el ⌈(n+1)(1−α)⌉-ésimo menor E de la categoría; el intervalo pasa a [lo − Q̂, hi + Q̂] (con recorte a ≥ 0; si queda lo > hi, ambos valen el punto medio redondeado). Para el pedido, E = y − q y Q̂ es el ⌈(n+1)τ⌉-ésimo menor E.

Aviso: CQR supone intercambiabilidad, que en series temporales no se cumple. Aquí es una corrección empírica, y por eso la cobertura se mide fuera de la calibración (en la ventana evaluada).

## Cobertura y ancho

Cobertura = proporción de reales con lo ≤ y ≤ hi (extremos incluidos); ancho = media de hi − lo. Media de las cuatro ventanas (D4).

| Modelo | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | 80,0 % | 95,5 % | 95,5 % | 3,663 | 3,663 |
| lightgbm_quantile | 95,0 % | 98,5 % | 98,5 % | 5,404 | 5,404 |
| empirical_quantile | 80,0 % | 90,8 % | 90,8 % | 2,988 | 2,988 |
| empirical_quantile | 95,0 % | 96,3 % | 96,8 % | 4,731 | 4,983 |

Por ventana:

| Modelo | Nivel | Ventana | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | 80,0 % | W1 | 95,4 % | 95,4 % | 3,531 | 3,531 |
| lightgbm_quantile | 80,0 % | W2 | 95,7 % | 95,7 % | 3,669 | 3,669 |
| lightgbm_quantile | 80,0 % | W3 | 95,7 % | 95,7 % | 3,740 | 3,740 |
| lightgbm_quantile | 80,0 % | W4 | 94,9 % | 94,9 % | 3,713 | 3,713 |
| lightgbm_quantile | 95,0 % | W1 | 98,5 % | 98,5 % | 5,241 | 5,241 |
| lightgbm_quantile | 95,0 % | W2 | 98,6 % | 98,6 % | 5,379 | 5,379 |
| lightgbm_quantile | 95,0 % | W3 | 98,8 % | 98,8 % | 5,525 | 5,525 |
| lightgbm_quantile | 95,0 % | W4 | 98,3 % | 98,3 % | 5,469 | 5,469 |
| empirical_quantile | 80,0 % | W1 | 91,6 % | 91,6 % | 2,943 | 2,943 |
| empirical_quantile | 80,0 % | W2 | 90,9 % | 90,9 % | 2,946 | 2,946 |
| empirical_quantile | 80,0 % | W3 | 91,0 % | 91,0 % | 3,014 | 3,014 |
| empirical_quantile | 80,0 % | W4 | 89,6 % | 89,6 % | 3,050 | 3,050 |
| empirical_quantile | 95,0 % | W1 | 96,7 % | 97,6 % | 4,667 | 5,168 |
| empirical_quantile | 95,0 % | W2 | 96,2 % | 96,2 % | 4,652 | 4,652 |
| empirical_quantile | 95,0 % | W3 | 96,5 % | 97,5 % | 4,765 | 5,274 |
| empirical_quantile | 95,0 % | W4 | 95,8 % | 95,8 % | 4,838 | 4,838 |

Intervalos con lo > hi que hubo que corregir tras CQR y filas con cuantiles cruzados antes de reordenar (tras reordenar no queda ninguno):

| Modelo | Ventana | lo > hi corregidos (80 %) | lo > hi corregidos (95 %) | Filas con cuantiles cruzados (antes de reordenar) | Filas previstas |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | W1 | 0 | 0 | 37.958 | 85.372 |
| lightgbm_quantile | W2 | 0 | 0 | 34.976 | 85.372 |
| lightgbm_quantile | W3 | 0 | 0 | 30.780 | 85.372 |
| lightgbm_quantile | W4 | 0 | 0 | 28.386 | 85.372 |
| empirical_quantile | W1 | 0 | 0 | 0 | 85.372 |
| empirical_quantile | W2 | 0 | 0 | 0 | 85.372 |
| empirical_quantile | W3 | 0 | 0 | 0 | 85.372 |
| empirical_quantile | W4 | 0 | 0 | 0 | 85.372 |

Q̂ de cada calibración:

| Modelo | Ventana | Calibración | Categoría | Q̂ | n calibración |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile | W1 | intervalo 80,0 % | FOODS | 0,0 | 40.196 |
| lightgbm_quantile | W1 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W1 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W1 | intervalo 95,0 % | FOODS | 0,0 | 40.196 |
| lightgbm_quantile | W1 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W1 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W1 | pedido τ = 0,750 | FOODS | 0,0 | 40.196 |
| lightgbm_quantile | W1 | pedido τ = 0,930 | HOBBIES | -1,0 | 15.820 |
| lightgbm_quantile | W1 | pedido τ = 0,921 | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W2 | intervalo 80,0 % | FOODS | 0,0 | 40.224 |
| lightgbm_quantile | W2 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W2 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W2 | intervalo 95,0 % | FOODS | 0,0 | 40.224 |
| lightgbm_quantile | W2 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W2 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W2 | pedido τ = 0,750 | FOODS | 0,0 | 40.224 |
| lightgbm_quantile | W2 | pedido τ = 0,930 | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W2 | pedido τ = 0,921 | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W3 | intervalo 80,0 % | FOODS | 0,0 | 40.236 |
| lightgbm_quantile | W3 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W3 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W3 | intervalo 95,0 % | FOODS | 0,0 | 40.236 |
| lightgbm_quantile | W3 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W3 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W3 | pedido τ = 0,750 | FOODS | 0,0 | 40.236 |
| lightgbm_quantile | W3 | pedido τ = 0,930 | HOBBIES | -1,0 | 15.820 |
| lightgbm_quantile | W3 | pedido τ = 0,921 | HOUSEHOLD | -1,0 | 29.316 |
| lightgbm_quantile | W4 | intervalo 80,0 % | FOODS | 0,0 | 40.236 |
| lightgbm_quantile | W4 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W4 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W4 | intervalo 95,0 % | FOODS | 0,0 | 40.236 |
| lightgbm_quantile | W4 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| lightgbm_quantile | W4 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| lightgbm_quantile | W4 | pedido τ = 0,750 | FOODS | 0,0 | 40.236 |
| lightgbm_quantile | W4 | pedido τ = 0,930 | HOBBIES | -1,0 | 15.820 |
| lightgbm_quantile | W4 | pedido τ = 0,921 | HOUSEHOLD | -1,0 | 29.316 |
| empirical_quantile | W1 | intervalo 80,0 % | FOODS | 0,0 | 40.196 |
| empirical_quantile | W1 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W1 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W1 | intervalo 95,0 % | FOODS | 1,0 | 40.196 |
| empirical_quantile | W1 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W1 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W1 | pedido τ = 0,750 | FOODS | 0,0 | 40.196 |
| empirical_quantile | W1 | pedido τ = 0,930 | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W1 | pedido τ = 0,921 | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W2 | intervalo 80,0 % | FOODS | 0,0 | 40.224 |
| empirical_quantile | W2 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W2 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W2 | intervalo 95,0 % | FOODS | 0,0 | 40.224 |
| empirical_quantile | W2 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W2 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W2 | pedido τ = 0,750 | FOODS | 0,0 | 40.224 |
| empirical_quantile | W2 | pedido τ = 0,930 | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W2 | pedido τ = 0,921 | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W3 | intervalo 80,0 % | FOODS | 0,0 | 40.236 |
| empirical_quantile | W3 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W3 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W3 | intervalo 95,0 % | FOODS | 1,0 | 40.236 |
| empirical_quantile | W3 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W3 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W3 | pedido τ = 0,750 | FOODS | 0,0 | 40.236 |
| empirical_quantile | W3 | pedido τ = 0,930 | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W3 | pedido τ = 0,921 | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W4 | intervalo 80,0 % | FOODS | 0,0 | 40.236 |
| empirical_quantile | W4 | intervalo 80,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W4 | intervalo 80,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W4 | intervalo 95,0 % | FOODS | 0,0 | 40.236 |
| empirical_quantile | W4 | intervalo 95,0 % | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W4 | intervalo 95,0 % | HOUSEHOLD | 0,0 | 29.316 |
| empirical_quantile | W4 | pedido τ = 0,750 | FOODS | 0,0 | 40.236 |
| empirical_quantile | W4 | pedido τ = 0,930 | HOBBIES | 0,0 | 15.820 |
| empirical_quantile | W4 | pedido τ = 0,921 | HOUSEHOLD | 0,0 | 29.316 |

## Cobertura de `lightgbm_quantile` por grupo

Media de las cuatro ventanas, sin y con CQR.

Por categoría:

| Categoría | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FOODS | 80,0 % | 94,1 % | 94,1 % | 4,648 | 4,648 |
| FOODS | 95,0 % | 98,0 % | 98,0 % | 6,774 | 6,774 |
| HOBBIES | 80,0 % | 96,4 % | 96,4 % | 2,956 | 2,956 |
| HOBBIES | 95,0 % | 98,9 % | 98,9 % | 4,754 | 4,754 |
| HOUSEHOLD | 80,0 % | 96,7 % | 96,7 % | 2,694 | 2,694 |
| HOUSEHOLD | 95,0 % | 99,0 % | 99,0 % | 3,873 | 3,873 |

Por clase de demanda (`sql/20`):

| Clase | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| erratic | 80,0 % | 91,3 % | 91,3 % | 9,960 | 9,960 |
| erratic | 95,0 % | 97,0 % | 97,0 % | 15,131 | 15,131 |
| intermittent | 80,0 % | 96,5 % | 96,5 % | 2,606 | 2,606 |
| intermittent | 95,0 % | 98,9 % | 98,9 % | 3,780 | 3,780 |
| lumpy | 80,0 % | 93,3 % | 93,3 % | 4,546 | 4,546 |
| lumpy | 95,0 % | 97,7 % | 97,7 % | 7,450 | 7,450 |
| sin_clase | 80,0 % | 94,6 % | 94,6 % | 3,089 | 3,089 |
| sin_clase | 95,0 % | 97,3 % | 97,3 % | 4,422 | 4,422 |
| smooth | 80,0 % | 92,3 % | 92,3 % | 9,359 | 9,359 |
| smooth | 95,0 % | 97,5 % | 97,5 % | 12,543 | 12,543 |

Por semana del horizonte:

| Semana | Nivel | Cobertura sin CQR | Cobertura con CQR | Ancho sin CQR | Ancho con CQR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| h 1-7 | 80,0 % | 96,0 % | 96,0 % | 3,672 | 3,672 |
| h 1-7 | 95,0 % | 98,8 % | 98,8 % | 5,438 | 5,438 |
| h 8-14 | 80,0 % | 95,4 % | 95,4 % | 3,687 | 3,687 |
| h 8-14 | 95,0 % | 98,5 % | 98,5 % | 5,413 | 5,413 |
| h 15-21 | 80,0 % | 95,3 % | 95,3 % | 3,662 | 3,662 |
| h 15-21 | 95,0 % | 98,4 % | 98,4 % | 5,393 | 5,393 |
| h 22-28 | 80,0 % | 95,2 % | 95,2 % | 3,631 | 3,631 |
| h 22-28 | 95,0 % | 98,4 % | 98,4 % | 5,370 | 5,370 |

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

Coste C3 (`coste.md`) de cinco pedidos: las previsiones de media de la media móvil 28 y de `lightgbm_direct`, el cuantil de pedido de cada categoría sin calibrar y con CQR, y el pedido del baseline empírico con CQR (misma calibración, para comparar a igualdad). Coste por ventana de 28 días y media de las cuatro, con el reparto en rotura y sobrestock.

| Modelo | Coste W1 | Coste W2 | Coste W3 | Coste W4 | Coste medio | Rotura (media) | Sobrestock (media) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile pedido | 46.361 € | 47.113 € | 47.232 € | 48.923 € | 47.407 € | 13.968 € | 33.440 € |
| lightgbm_quantile pedido + CQR | 46.596 € | 47.113 € | 46.707 € | 50.270 € | 47.671 € | 18.274 € | 29.397 € |
| empirical_quantile pedido + CQR | 46.426 € | 47.575 € | 49.005 € | 52.578 € | 48.896 € | 24.716 € | 24.180 € |
| lightgbm_direct (media) | 63.526 € | 63.289 € | 63.300 € | 68.492 € | 64.652 € | 54.855 € | 9.797 € |
| moving_average_28 (media) | 63.847 € | 64.736 € | 67.615 € | 71.102 € | 66.825 € | 56.706 € | 10.119 € |

### Ahorro frente a `moving_average_28`

Ahorro = coste de la media móvil − coste del pedido (positivo = ahorra); `Anualizado` es una extrapolación simple (× 365/28).

| Modelo | Ahorro W1 | Ahorro W2 | Ahorro W3 | Ahorro W4 | Ahorro medio | Ahorro medio (%) | Ahorra (x/4) | Anualizado |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile pedido | 17.487 € | 17.623 € | 20.383 € | 22.179 € | 19.418 € | 29,1 % | 4/4 | 253.127 € |
| lightgbm_quantile pedido + CQR | 17.252 € | 17.623 € | 20.908 € | 20.832 € | 19.154 € | 28,7 % | 4/4 | 249.681 € |
| empirical_quantile pedido + CQR | 17.422 € | 17.162 € | 18.610 € | 18.524 € | 17.929 € | 26,8 % | 4/4 | 233.720 € |
| lightgbm_direct (media) | 321 € | 1.447 € | 4.315 € | 2.610 € | 2.173 € | 3,3 % | 4/4 | 28.331 € |

### Ahorro frente a `lightgbm_direct`

| Modelo | Ahorro W1 | Ahorro W2 | Ahorro W3 | Ahorro W4 | Ahorro medio | Ahorro medio (%) | Ahorra (x/4) | Anualizado |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_quantile pedido | 17.165 € | 16.177 € | 16.067 € | 19.569 € | 17.245 € | 26,7 % | 4/4 | 224.795 € |
| lightgbm_quantile pedido + CQR | 16.930 € | 16.177 € | 16.592 € | 18.222 € | 16.980 € | 26,3 % | 4/4 | 221.350 € |
| empirical_quantile pedido + CQR | 17.100 € | 15.715 € | 14.294 € | 15.914 € | 15.756 € | 24,4 % | 4/4 | 205.388 € |
| moving_average_28 (media) | -321 € | -1.447 € | -4.315 € | -2.610 € | -2.173 € | -3,4 % | 0/4 | -28.331 € |

### Por categoría

| Categoría | Modelo | Coste medio | Rotura (media) | Sobrestock (media) |
| :--- | ---: | ---: | ---: | ---: |
| FOODS | lightgbm_quantile pedido | 30.203 € | 10.918 € | 19.285 € |
| FOODS | lightgbm_quantile pedido + CQR | 30.203 € | 10.918 € | 19.285 € |
| FOODS | empirical_quantile pedido + CQR | 31.334 € | 17.233 € | 14.101 € |
| FOODS | lightgbm_direct (media) | 32.760 € | 25.349 € | 7.411 € |
| FOODS | moving_average_28 (media) | 33.895 € | 26.154 € | 7.741 € |
| HOBBIES | lightgbm_quantile pedido | 6.593 € | 1.197 € | 5.396 € |
| HOBBIES | lightgbm_quantile pedido + CQR | 6.699 € | 3.140 € | 3.558 € |
| HOBBIES | empirical_quantile pedido + CQR | 6.431 € | 2.390 € | 4.041 € |
| HOBBIES | lightgbm_direct (media) | 12.581 € | 11.699 € | 882 € |
| HOBBIES | moving_average_28 (media) | 12.858 € | 11.980 € | 879 € |
| HOUSEHOLD | lightgbm_quantile pedido | 10.611 € | 1.852 € | 8.759 € |
| HOUSEHOLD | lightgbm_quantile pedido + CQR | 10.770 € | 4.215 € | 6.554 € |
| HOUSEHOLD | empirical_quantile pedido + CQR | 11.131 € | 5.093 € | 6.038 € |
| HOUSEHOLD | lightgbm_direct (media) | 19.311 € | 17.807 € | 1.504 € |
| HOUSEHOLD | moving_average_28 (media) | 20.072 € | 18.572 € | 1.500 € |

## Conclusiones

- Intervalo del 80,0 %: sin calibrar la cobertura es 95,5 % y se pasa; con CQR no cambia (cobertura 95,5 % y ancho 3,663): los Q̂ no desplazan los límites.
- Intervalo del 95,0 %: sin calibrar la cobertura es 98,5 % y se pasa; con CQR no cambia (cobertura 98,5 % y ancho 5,404): los Q̂ no desplazan los límites.
- Pinball: `lightgbm_quantile` mejora al baseline empírico en 6 de 7 cuantiles (mejora media 8,1 %): no bate al baseline empírico en todos los cuantiles.
- Pedido en €: el de menor coste medio es `lightgbm_quantile pedido` con 47.407 € por ventana.
- Pedir el cuantil de cada categoría sin calibrar ahorra 17.245 € por ventana (26,7 %) frente a `lightgbm_direct`; ahorra en 4 de 4 ventanas.
- Pedir el cuantil de cada categoría sin calibrar ahorra 19.418 € por ventana (29,1 %) frente a `moving_average_28`; ahorra en 4 de 4 ventanas.
- Pedir el cuantil de cada categoría con CQR ahorra 16.980 € por ventana (26,3 %) frente a `lightgbm_direct`; ahorra en 4 de 4 ventanas.
- Pedir el cuantil de cada categoría con CQR ahorra 19.154 € por ventana (28,7 %) frente a `moving_average_28`; ahorra en 4 de 4 ventanas.

Las conclusiones dependen de los supuestos de coste C1-C2 y no incluyen contraste estadístico (bootstrap, tarea 4.4).
