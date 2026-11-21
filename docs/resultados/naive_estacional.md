# Análisis del naive estacional por serie

Análisis de las series en las que `seasonal_naive_7` tiene menos error absoluto que la media móvil 28 o `lightgbm_direct`. Se genera sin reentrenar desde `data/interim/backtesting/predictions.parquet`, los reales de la base y `sales_eda`; no se edita a mano.

- Fecha de generación: 2026-11-21
- Para regenerarlo: `uv run python -m demandcast.evaluation.analisis_naive_estacional`. Si faltan predicciones, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_backtesting`.
- Corte temporal del perfil: `sales_eda`, que termina el 2016-01-31, antes de W1. Hay 11 series con al menos una característica NULL.

Definiciones:

- **Error de una serie y modelo** = Σ|real − previsión| en las cuatro ventanas, solo en días con real (D6).
- El naive **gana** si su error es estrictamente menor; **empata** si es igual (con tolerancia 1e-06 por el redondeo de las sumas); los empates no entran en el % de victorias.
- **Ganancia relativa** = (error rival − error naive) / error rival; es NaN si el rival tiene error 0.
- El perfil usa los últimos 364 días de `sales_eda`, excluye `store_closed` y no usa días de backtesting: fuerza semanal, proporción de ceros, nivel y ratio de tendencia.
- **Fuerza semanal** (`weekly_strength`) = ε², la varianza explicada por el día de la semana corregida por su sesgo: η² sale > 0 aunque no haya patrón (≈ 6/363 con 364 días), ε² resta ese sesgo y vale ≈ 0 sin patrón (puede ser algo negativo).

## Recuento

`Cuota del error` es la fracción de Σ|error del rival| que recae sobre las series donde gana el naive; `Error ahorrado`, la fracción de ese error total que el naive ahorra en ellas (Σ(error rival − error naive) en las series que gana). `% victorias` excluye empates.

| Rival | Gana | Empata | Pierde | % victorias | Gana 4/4 | Cuota del error | Error ahorrado |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_average_28 | 686 | 47 | 2.316 | 22,9 % | 55 | 15,4 % | 1,8 % |
| lightgbm_direct | 767 | 0 | 2.282 | 25,2 % | 211 | 13,9 % | 2,0 % |

## Por grupo

Victorias, empates y derrotas por rival. Las series sin clase histórica se muestran como `sin_clase`.

### Categoría (`cat_id`)

Frente a `moving_average_28`:

| Categoría | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS | 1.437 | 256 / 16 / 1.165 | 18,0 % |
| HOBBIES | 565 | 164 / 10 / 391 | 29,5 % |
| HOUSEHOLD | 1.047 | 266 / 21 / 760 | 25,9 % |

Frente a `lightgbm_direct`:

| Categoría | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS | 1.437 | 262 / 0 / 1.175 | 18,2 % |
| HOBBIES | 565 | 195 / 0 / 370 | 34,5 % |
| HOUSEHOLD | 1.047 | 310 / 0 / 737 | 29,6 % |

### Departamento (`dept_id`)

Frente a `moving_average_28`:

| Departamento | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS_1 | 216 | 36 / 3 / 177 | 16,9 % |
| FOODS_2 | 398 | 81 / 0 / 317 | 20,4 % |
| FOODS_3 | 823 | 139 / 13 / 671 | 17,2 % |
| HOBBIES_1 | 416 | 108 / 6 / 302 | 26,3 % |
| HOBBIES_2 | 149 | 56 / 4 / 89 | 38,6 % |
| HOUSEHOLD_1 | 532 | 87 / 6 / 439 | 16,5 % |
| HOUSEHOLD_2 | 515 | 179 / 15 / 321 | 35,8 % |

Frente a `lightgbm_direct`:

| Departamento | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS_1 | 216 | 45 / 0 / 171 | 20,8 % |
| FOODS_2 | 398 | 77 / 0 / 321 | 19,3 % |
| FOODS_3 | 823 | 140 / 0 / 683 | 17,0 % |
| HOBBIES_1 | 416 | 117 / 0 / 299 | 28,1 % |
| HOBBIES_2 | 149 | 78 / 0 / 71 | 52,3 % |
| HOUSEHOLD_1 | 532 | 98 / 0 / 434 | 18,4 % |
| HOUSEHOLD_2 | 515 | 212 / 0 / 303 | 41,2 % |

### Clase de demanda (`demand_class`)

Frente a `moving_average_28`:

| Clase | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| erratic | 81 | 13 / 0 / 68 | 16,0 % |
| intermittent | 2.195 | 555 / 40 / 1.600 | 25,8 % |
| lumpy | 537 | 100 / 6 / 431 | 18,8 % |
| sin_clase | 1 | 0 / 0 / 1 | 0,0 % |
| smooth | 235 | 18 / 1 / 216 | 7,7 % |

Frente a `lightgbm_direct`:

| Clase | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| erratic | 81 | 9 / 0 / 72 | 11,1 % |
| intermittent | 2.195 | 653 / 0 / 1.542 | 29,7 % |
| lumpy | 537 | 98 / 0 / 439 | 18,2 % |
| sin_clase | 1 | 0 / 0 / 1 | 0,0 % |
| smooth | 235 | 7 / 0 / 228 | 3,0 % |

## Por perfil

Quintiles calculados sobre todas las series con valor no NULL; los límites son inclusivos. Las series sin perfil aparecen en una fila aparte.

### Nivel de ventas (`mean_sales`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,0 % |
| Q1 | [0,000, 0,281] | 610 | 269 / 32 / 309 | 46,5 % |
| Q2 | [0,281, 0,551] | 610 | 194 / 8 / 408 | 32,2 % |
| Q3 | [0,551, 0,948] | 609 | 115 / 4 / 490 | 19,0 % |
| Q4 | [0,948, 1,777] | 610 | 48 / 1 / 561 | 7,9 % |
| Q5 | [1,788, 47,821] | 609 | 60 / 2 / 547 | 9,9 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,0 % |
| Q1 | [0,000, 0,281] | 610 | 334 / 0 / 276 | 54,8 % |
| Q2 | [0,281, 0,551] | 610 | 219 / 0 / 391 | 35,9 % |
| Q3 | [0,551, 0,948] | 609 | 120 / 0 / 489 | 19,7 % |
| Q4 | [0,948, 1,777] | 610 | 49 / 0 / 561 | 8,0 % |
| Q5 | [1,788, 47,821] | 609 | 45 / 0 / 564 | 7,4 % |

### Proporción de ceros (`zero_share`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,0 % |
| Q1 | [0,000, 0,320] | 610 | 35 / 0 / 575 | 5,7 % |
| Q2 | [0,320, 0,510] | 610 | 67 / 0 / 543 | 11,0 % |
| Q3 | [0,510, 0,661] | 609 | 125 / 1 / 483 | 20,6 % |
| Q4 | [0,661, 0,793] | 610 | 203 / 12 / 395 | 33,9 % |
| Q5 | [0,793, 1,000] | 609 | 256 / 34 / 319 | 44,5 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,0 % |
| Q1 | [0,000, 0,320] | 610 | 28 / 0 / 582 | 4,6 % |
| Q2 | [0,320, 0,510] | 610 | 60 / 0 / 550 | 9,8 % |
| Q3 | [0,510, 0,661] | 609 | 126 / 0 / 483 | 20,7 % |
| Q4 | [0,661, 0,793] | 610 | 228 / 0 / 382 | 37,4 % |
| Q5 | [0,793, 1,000] | 609 | 325 / 0 / 284 | 53,4 % |

### Fuerza semanal (`weekly_strength`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 3 / 2 / 4 | 42,9 % |
| Q1 | [-0,033, -0,002] | 608 | 197 / 18 / 393 | 33,4 % |
| Q2 | [-0,002, 0,007] | 608 | 164 / 8 / 436 | 27,3 % |
| Q3 | [0,007, 0,019] | 608 | 153 / 11 / 444 | 25,6 % |
| Q4 | [0,019, 0,043] | 608 | 108 / 7 / 493 | 18,0 % |
| Q5 | [0,043, 0,475] | 608 | 61 / 1 / 546 | 10,0 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 5 / 0 / 4 | 55,6 % |
| Q1 | [-0,033, -0,002] | 608 | 226 / 0 / 382 | 37,2 % |
| Q2 | [-0,002, 0,007] | 608 | 196 / 0 / 412 | 32,2 % |
| Q3 | [0,007, 0,019] | 608 | 181 / 0 / 427 | 29,8 % |
| Q4 | [0,019, 0,043] | 608 | 109 / 0 / 499 | 17,9 % |
| Q5 | [0,043, 0,475] | 608 | 50 / 0 / 558 | 8,2 % |

### Tendencia (`trend_ratio`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 2 / 2 / 5 | 28,6 % |
| Q1 | [0,000, 0,444] | 608 | 189 / 39 / 380 | 33,2 % |
| Q2 | [0,444, 0,788] | 608 | 145 / 1 / 462 | 23,9 % |
| Q3 | [0,789, 1,043] | 608 | 114 / 1 / 493 | 18,8 % |
| Q4 | [1,044, 1,350] | 608 | 96 / 3 / 509 | 15,9 % |
| Q5 | [1,351, 299,107] | 608 | 140 / 1 / 467 | 23,1 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 4 / 0 / 5 | 44,4 % |
| Q1 | [0,000, 0,444] | 608 | 281 / 0 / 327 | 46,2 % |
| Q2 | [0,444, 0,788] | 608 | 169 / 0 / 439 | 27,8 % |
| Q3 | [0,789, 1,043] | 608 | 119 / 0 / 489 | 19,6 % |
| Q4 | [1,044, 1,350] | 608 | 88 / 0 / 520 | 14,5 % |
| Q5 | [1,351, 299,107] | 608 | 106 / 0 / 502 | 17,4 % |

## El efecto de los ceros

Comparación con el pronóstico constante 0 (error = Σ ventas reales). Si el 0 también bate al rival donde gana el naive, su ventaja viene de prever ceros en series intermitentes.

| Rival | Series | Grupo | El 0 bate al rival | El 0 no es peor que el naive | Mediana de días con previsión 0 del naive | Naive con > 80 % de días a 0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_average_28 | 686 | Gana el naive | 91,5 % | 87,0 % | 82,1 % | 57,7 % |
| moving_average_28 | 2.316 | Pierde el naive | 47,8 % | 69,7 % | 50,0 % | 10,8 % |
| lightgbm_direct | 767 | Gana el naive | 94,7 % | 91,1 % | 85,7 % | 66,4 % |
| lightgbm_direct | 2.282 | Pierde el naive | 44,2 % | 68,4 % | 46,4 % | 7,8 % |

## Ganadoras frente a perdedoras

Comparación frente a `moving_average_28`. Medianas del perfil fijo; los empates se excluyen.

| Resultado | Series | mean_sales | zero_share | weekly_strength | trend_ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ganadoras | 686 | 0,364 | 0,745 | 0,006 | 0,801 |
| Perdedoras | 2.316 | 0,898 | 0,521 | 0,015 | 0,950 |

## Top 15 por error absoluto ahorrado

Series que ganan a `moving_average_28`, ordenadas por `error rival − error naive`. Los errores son sumas absolutas en las cuatro ventanas.

| id | Categoría | Clase | mean_sales | zero_share | weekly_strength | trend_ratio | Error seasonal | Error media móvil | Error LightGBM | Ahorro | Ventanas ganadas vs MA | Ventanas ganadas vs LGBM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FOODS_3_785_CA_1_evaluation | FOODS | erratic | 15,240 | 0,259 | 0,022 | 0,652 | 385,0 | 885,0 | 697,0 | 500,0 | 2/4 | 3/4 |
| FOODS_3_324_CA_1_evaluation | FOODS | smooth | 8,661 | 0,259 | 0,012 | 0,800 | 283,0 | 581,3 | 449,2 | 298,3 | 2/4 | 3/4 |
| FOODS_3_090_CA_1_evaluation | FOODS | intermittent | 47,821 | 0,256 | 0,061 | 0,929 | 1.686,0 | 1.890,4 | 1.701,0 | 204,4 | 4/4 | 1/4 |
| FOODS_3_252_CA_1_evaluation | FOODS | smooth | 40,025 | 0,000 | 0,475 | 0,623 | 1.150,0 | 1.305,1 | 967,2 | 155,1 | 3/4 | 1/4 |
| FOODS_3_714_CA_1_evaluation | FOODS | smooth | 24,581 | 0,000 | 0,452 | 0,545 | 690,0 | 816,3 | 615,1 | 126,3 | 3/4 | 1/4 |
| FOODS_3_578_CA_1_evaluation | FOODS | lumpy | 4,477 | 0,298 | 0,017 | 0,954 | 182,0 | 306,1 | 288,7 | 124,1 | 2/4 | 3/4 |
| FOODS_3_008_CA_1_evaluation | FOODS | lumpy | 3,463 | 0,601 | 0,006 | 1,159 | 50,0 | 161,0 | 229,0 | 111,0 | 1/4 | 4/4 |
| FOODS_3_073_CA_1_evaluation | FOODS | lumpy | 2,468 | 0,667 | 0,000 | 3,824 | 294,0 | 394,0 | 309,3 | 100,0 | 2/4 | 3/4 |
| FOODS_3_711_CA_1_evaluation | FOODS | lumpy | 6,289 | 0,526 | -0,006 | 0,902 | 688,0 | 785,0 | 812,5 | 97,0 | 2/4 | 2/4 |
| FOODS_3_362_CA_1_evaluation | FOODS | intermittent | 12,760 | 0,391 | 0,053 | 0,000 | 856,0 | 929,6 | 743,3 | 73,6 | 2/4 | 2/4 |
| FOODS_3_282_CA_1_evaluation | FOODS | smooth | 26,719 | 0,041 | 0,152 | 0,875 | 1.081,0 | 1.149,6 | 857,9 | 68,6 | 2/4 | 1/4 |
| FOODS_3_007_CA_1_evaluation | FOODS | lumpy | 4,028 | 0,449 | 0,013 | 0,813 | 335,0 | 402,3 | 361,9 | 67,3 | 2/4 | 2/4 |
| HOUSEHOLD_1_410_CA_1_evaluation | HOUSEHOLD | intermittent | 4,083 | 0,466 | 0,042 | 1,856 | 427,0 | 490,8 | 407,4 | 63,8 | 3/4 | 2/4 |
| FOODS_3_511_CA_1_evaluation | FOODS | intermittent | 9,094 | 0,551 | 0,040 | 2,701 | 670,0 | 731,8 | 735,1 | 61,8 | 2/4 | 1/4 |
| FOODS_3_077_CA_1_evaluation | FOODS | intermittent | 7,094 | 0,165 | 0,000 | 1,442 | 489,0 | 550,0 | 584,1 | 61,0 | 2/4 | 2/4 |

## Conclusiones

- **Dónde gana.** Frente a la media móvil, el naive estacional gana sobre todo en series de poca venta e intermitentes: su tasa de victorias baja de 46,5 % en el Q1 de `mean_sales` a 9,9 % en el Q5, y sube de 5,7 % a 44,5 % del Q1 al Q5 de `zero_share`. La estacionalidad semanal **no** explica la ventaja: cuanto más fuerte es el patrón semanal, menos gana (33,4 % en el Q1 de `weekly_strength` y 10,0 % en el Q5).
- **Por qué gana.** En las series que gana a la media móvil, el pronóstico constante 0 también la bate en el 91,5 % y no es peor que el naive estacional en el 87,0 %; la mediana de días que el naive prevé 0 es 82,1 % (frente a 50,0 % en las que pierde). El error absoluto premia prever la mediana, que en una serie intermitente es 0; la media móvil prevé la media (> 0) y paga ese sesgo cada día sin venta. El naive estacional gana sobre todo porque copia los ceros, no por el patrón semanal.
- **Cuánto pesa.** Esas series suponen el 15,4 % del error de la media móvil, y lo que el naive ahorra en ellas es el 1,8 % de ese error total.
- **Frente a `lightgbm_direct`.** Gana en más series (25,2 % frente a 22,9 %) y ahorra más (2,0 % del error del rival frente a 1,8 %); en esas victorias el 0 bate a LightGBM en el 94,7 %. En cambio, en el Q5 de `weekly_strength` gana menos (8,2 % frente a 10,0 %) y en el Q5 de `mean_sales` menos (7,4 % frente a 9,9 %): el modelo directo, que también prevé una media, sufre igual o más el efecto de los ceros en las series intermitentes, pero recoge mejor que la media móvil el patrón semanal y el nivel de las series grandes.
- Todo el análisis es descriptivo. No se realizó bootstrap, intervalo, contraste estadístico ni selector por serie; tampoco prueba causalidad.
