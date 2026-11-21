# Análisis del naive estacional por serie

Análisis de las series en las que `seasonal_naive_7` tiene menos error absoluto que la media móvil 28 o `lightgbm_direct`. Se genera sin reentrenar desde `data/interim/backtesting/predictions.parquet`, los reales de la base y `sales_eda`; no se edita a mano.

- Fecha de generación: 2026-11-21
- Para regenerarlo: `uv run python -m demandcast.evaluation.analisis_naive_estacional`. Si faltan predicciones, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_backtesting`.
- Corte temporal del perfil: `sales_eda`, que termina el 2016-01-31, antes de W1. Hay 11 series con al menos una característica NULL.

Definiciones:

- **Error de una serie y modelo** = Σ|real − previsión| en las cuatro ventanas, solo en días con real (D6).
- El naive **gana** si su error es estrictamente menor; **empata** si es igual; los empates no entran en el % de victorias.
- **Ganancia relativa** = (error rival − error naive) / error rival; es NaN si el rival tiene error 0.
- El perfil usa los últimos 364 días de `sales_eda`, excluye `store_closed` y no usa días de backtesting: η² semanal, proporción de ceros, nivel y ratio de tendencia.

## Recuento

`Cuota del error` es la fracción de Σ|error del rival| que recae sobre las series donde gana el naive. `% victorias` excluye empates.

| Rival | Gana | Empata | Pierde | % victorias | Gana 4/4 | Cuota del error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_average_28 | 686 | 43 | 2.320 | 22,821 % | 60 | 15,421 % |
| lightgbm_direct | 767 | 0 | 2.282 | 25,156 % | 211 | 13,884 % |

## Por grupo

Victorias, empates y derrotas por rival. Las series sin clase histórica se muestran como `sin_clase`.

### Categoría (`cat_id`)

Frente a `moving_average_28`:

| Categoría | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS | 1.437 | 256 / 14 / 1.167 | 17,990 % |
| HOBBIES | 565 | 164 / 9 / 392 | 29,496 % |
| HOUSEHOLD | 1.047 | 266 / 20 / 761 | 25,901 % |

Frente a `lightgbm_direct`:

| Categoría | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS | 1.437 | 262 / 0 / 1.175 | 18,232 % |
| HOBBIES | 565 | 195 / 0 / 370 | 34,513 % |
| HOUSEHOLD | 1.047 | 310 / 0 / 737 | 29,608 % |

### Departamento (`dept_id`)

Frente a `moving_average_28`:

| Departamento | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS_1 | 216 | 36 / 2 / 178 | 16,822 % |
| FOODS_2 | 398 | 81 / 0 / 317 | 20,352 % |
| FOODS_3 | 823 | 139 / 12 / 672 | 17,139 % |
| HOBBIES_1 | 416 | 108 / 5 / 303 | 26,277 % |
| HOBBIES_2 | 149 | 56 / 4 / 89 | 38,621 % |
| HOUSEHOLD_1 | 532 | 87 / 6 / 439 | 16,540 % |
| HOUSEHOLD_2 | 515 | 179 / 14 / 322 | 35,729 % |

Frente a `lightgbm_direct`:

| Departamento | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| FOODS_1 | 216 | 45 / 0 / 171 | 20,833 % |
| FOODS_2 | 398 | 77 / 0 / 321 | 19,347 % |
| FOODS_3 | 823 | 140 / 0 / 683 | 17,011 % |
| HOBBIES_1 | 416 | 117 / 0 / 299 | 28,125 % |
| HOBBIES_2 | 149 | 78 / 0 / 71 | 52,349 % |
| HOUSEHOLD_1 | 532 | 98 / 0 / 434 | 18,421 % |
| HOUSEHOLD_2 | 515 | 212 / 0 / 303 | 41,165 % |

### Clase de demanda (`demand_class`)

Frente a `moving_average_28`:

| Clase | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| erratic | 81 | 13 / 0 / 68 | 16,049 % |
| intermittent | 2.195 | 555 / 37 / 1.603 | 25,718 % |
| lumpy | 537 | 100 / 5 / 432 | 18,797 % |
| sin_clase | 1 | 0 / 0 / 1 | 0,000 % |
| smooth | 235 | 18 / 1 / 216 | 7,692 % |

Frente a `lightgbm_direct`:

| Clase | Series | Gana / empata / pierde | % victorias (sin empates) |
| :--- | ---: | ---: | ---: |
| erratic | 81 | 9 / 0 / 72 | 11,111 % |
| intermittent | 2.195 | 653 / 0 / 1.542 | 29,749 % |
| lumpy | 537 | 98 / 0 / 439 | 18,250 % |
| sin_clase | 1 | 0 / 0 / 1 | 0,000 % |
| smooth | 235 | 7 / 0 / 228 | 2,979 % |

## Por perfil

Quintiles calculados sobre todas las series con valor no NULL; los límites son inclusivos. Las series sin perfil aparecen en una fila aparte.

### Nivel de ventas (`mean_sales`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,000 % |
| Q1 | [0,000, 0,281] | 610 | 269 / 30 / 311 | 46,379 % |
| Q2 | [0,281, 0,551] | 610 | 194 / 8 / 408 | 32,226 % |
| Q3 | [0,551, 0,948] | 609 | 115 / 2 / 492 | 18,946 % |
| Q4 | [0,948, 1,777] | 610 | 48 / 1 / 561 | 7,882 % |
| Q5 | [1,788, 47,821] | 609 | 60 / 2 / 547 | 9,885 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,000 % |
| Q1 | [0,000, 0,281] | 610 | 334 / 0 / 276 | 54,754 % |
| Q2 | [0,281, 0,551] | 610 | 219 / 0 / 391 | 35,902 % |
| Q3 | [0,551, 0,948] | 609 | 120 / 0 / 489 | 19,704 % |
| Q4 | [0,948, 1,777] | 610 | 49 / 0 / 561 | 8,033 % |
| Q5 | [1,788, 47,821] | 609 | 45 / 0 / 564 | 7,389 % |

### Proporción de ceros (`zero_share`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,000 % |
| Q1 | [0,000, 0,320] | 610 | 35 / 0 / 575 | 5,738 % |
| Q2 | [0,320, 0,510] | 610 | 67 / 0 / 543 | 10,984 % |
| Q3 | [0,510, 0,661] | 609 | 125 / 0 / 484 | 20,525 % |
| Q4 | [0,661, 0,793] | 610 | 203 / 10 / 397 | 33,833 % |
| Q5 | [0,793, 1,000] | 609 | 256 / 33 / 320 | 44,444 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 1 | 0 / 0 / 1 | 0,000 % |
| Q1 | [0,000, 0,320] | 610 | 28 / 0 / 582 | 4,590 % |
| Q2 | [0,320, 0,510] | 610 | 60 / 0 / 550 | 9,836 % |
| Q3 | [0,510, 0,661] | 609 | 126 / 0 / 483 | 20,690 % |
| Q4 | [0,661, 0,793] | 610 | 228 / 0 / 382 | 37,377 % |
| Q5 | [0,793, 1,000] | 609 | 325 / 0 / 284 | 53,366 % |

### Fuerza semanal (`weekly_strength`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 3 / 2 / 4 | 42,857 % |
| Q1 | [0,001, 0,014] | 608 | 198 / 17 / 393 | 33,503 % |
| Q2 | [0,014, 0,023] | 608 | 163 / 8 / 437 | 27,167 % |
| Q3 | [0,023, 0,035] | 608 | 153 / 10 / 445 | 25,585 % |
| Q4 | [0,035, 0,058] | 608 | 108 / 5 / 495 | 17,910 % |
| Q5 | [0,058, 0,484] | 608 | 61 / 1 / 546 | 10,049 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 5 / 0 / 4 | 55,556 % |
| Q1 | [0,001, 0,014] | 608 | 226 / 0 / 382 | 37,171 % |
| Q2 | [0,014, 0,023] | 608 | 196 / 0 / 412 | 32,237 % |
| Q3 | [0,023, 0,035] | 608 | 180 / 0 / 428 | 29,605 % |
| Q4 | [0,035, 0,058] | 608 | 110 / 0 / 498 | 18,092 % |
| Q5 | [0,058, 0,484] | 608 | 50 / 0 / 558 | 8,224 % |

### Tendencia (`trend_ratio`)

Frente a `moving_average_28`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 2 / 2 / 5 | 28,571 % |
| Q1 | [0,000, 0,444] | 608 | 189 / 38 / 381 | 33,158 % |
| Q2 | [0,444, 0,788] | 608 | 145 / 0 / 463 | 23,849 % |
| Q3 | [0,789, 1,043] | 608 | 114 / 0 / 494 | 18,750 % |
| Q4 | [1,044, 1,350] | 608 | 96 / 2 / 510 | 15,842 % |
| Q5 | [1,351, 299,107] | 608 | 140 / 1 / 467 | 23,064 % |

Frente a `lightgbm_direct`:

| Quintil | Límite | Series | Gana / empata / pierde | % victorias |
| :--- | ---: | ---: | ---: | ---: |
| Sin perfil | n/d | 9 | 4 / 0 / 5 | 44,444 % |
| Q1 | [0,000, 0,444] | 608 | 281 / 0 / 327 | 46,217 % |
| Q2 | [0,444, 0,788] | 608 | 169 / 0 / 439 | 27,796 % |
| Q3 | [0,789, 1,043] | 608 | 119 / 0 / 489 | 19,572 % |
| Q4 | [1,044, 1,350] | 608 | 88 / 0 / 520 | 14,474 % |
| Q5 | [1,351, 299,107] | 608 | 106 / 0 / 502 | 17,434 % |

## Ganadoras frente a perdedoras

Comparación frente a `moving_average_28`. Medianas del perfil fijo; los empates se excluyen.

| Resultado | Series | mean_sales | zero_share | weekly_strength | trend_ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ganadoras | 686 | 0,364 | 0,745 | 0,022 | 0,801 |
| Perdedoras | 2.320 | 0,895 | 0,523 | 0,032 | 0,950 |

## Top 15 por error absoluto ahorrado

Series que ganan a `moving_average_28`, ordenadas por `error rival − error naive`. Los errores son sumas absolutas en las cuatro ventanas.

| id | Categoría | Clase | mean_sales | zero_share | weekly_strength | trend_ratio | Error seasonal | Error media móvil | Error LightGBM | Ahorro | Ventanas ganadas vs MA | Ventanas ganadas vs LGBM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FOODS_3_785_CA_1_evaluation | FOODS | erratic | 15,240 | 0,259 | 0,038 | 0,652 | 385,000 | 885,000 | 696,994 | 500,000 | 2/4 | 3/4 |
| FOODS_3_324_CA_1_evaluation | FOODS | smooth | 8,661 | 0,259 | 0,028 | 0,800 | 283,000 | 581,286 | 449,230 | 298,286 | 2/4 | 3/4 |
| FOODS_3_090_CA_1_evaluation | FOODS | intermittent | 47,821 | 0,256 | 0,077 | 0,929 | 1686,000 | 1890,357 | 1701,015 | 204,357 | 4/4 | 1/4 |
| FOODS_3_252_CA_1_evaluation | FOODS | smooth | 40,025 | 0,000 | 0,484 | 0,623 | 1150,000 | 1305,143 | 967,236 | 155,143 | 3/4 | 1/4 |
| FOODS_3_714_CA_1_evaluation | FOODS | smooth | 24,581 | 0,000 | 0,461 | 0,545 | 690,000 | 816,286 | 615,065 | 126,286 | 3/4 | 1/4 |
| FOODS_3_578_CA_1_evaluation | FOODS | lumpy | 4,477 | 0,298 | 0,033 | 0,954 | 182,000 | 306,071 | 288,678 | 124,071 | 2/4 | 3/4 |
| FOODS_3_008_CA_1_evaluation | FOODS | lumpy | 3,463 | 0,601 | 0,022 | 1,159 | 50,000 | 161,000 | 228,980 | 111,000 | 1/4 | 4/4 |
| FOODS_3_073_CA_1_evaluation | FOODS | lumpy | 2,468 | 0,667 | 0,017 | 3,824 | 294,000 | 394,000 | 309,328 | 100,000 | 2/4 | 3/4 |
| FOODS_3_711_CA_1_evaluation | FOODS | lumpy | 6,289 | 0,526 | 0,011 | 0,902 | 688,000 | 785,000 | 812,520 | 97,000 | 2/4 | 2/4 |
| FOODS_3_362_CA_1_evaluation | FOODS | intermittent | 12,760 | 0,391 | 0,069 | 0,000 | 856,000 | 929,571 | 743,292 | 73,571 | 2/4 | 2/4 |
| FOODS_3_282_CA_1_evaluation | FOODS | smooth | 26,719 | 0,041 | 0,166 | 0,875 | 1081,000 | 1149,643 | 857,852 | 68,643 | 2/4 | 1/4 |
| FOODS_3_007_CA_1_evaluation | FOODS | lumpy | 4,028 | 0,449 | 0,030 | 0,813 | 335,000 | 402,286 | 361,861 | 67,286 | 2/4 | 2/4 |
| HOUSEHOLD_1_410_CA_1_evaluation | HOUSEHOLD | intermittent | 4,083 | 0,466 | 0,058 | 1,856 | 427,000 | 490,786 | 407,414 | 63,786 | 3/4 | 2/4 |
| FOODS_3_511_CA_1_evaluation | FOODS | intermittent | 9,094 | 0,551 | 0,056 | 2,701 | 670,000 | 731,786 | 735,092 | 61,786 | 2/4 | 1/4 |
| FOODS_3_077_CA_1_evaluation | FOODS | intermittent | 7,094 | 0,165 | 0,017 | 1,442 | 489,000 | 550,000 | 584,073 | 61,000 | 2/4 | 2/4 |

## Conclusiones

- Frente a `moving_average_28`, la mayor tasa por categoría aparece en `HOBBIES` (29,496 %, 565 series). Es una concentración descriptiva, no una regla de selección.
- En los perfiles, el máximo frente a la media móvil está en Q1 de `mean_sales` (46,379 %). El desglose completo puede verse en la sección anterior; los empates quedan fuera del denominador.
- Las series donde gana al baseline representan 15,421 % del error total de la media móvil, por lo que su ventaja no se debe evaluar solo por número de series.
- Frente a `lightgbm_direct` gana en 25,156 % de las series sin empate, frente a 22,821 % con la media móvil. La tasa sube; en este conjunto no hay evidencia descriptiva de que el modelo directo capture mejor ese patrón que la media móvil.
- Todo el análisis es descriptivo. No se realizó bootstrap, intervalo, contraste estadístico ni selector por serie; tampoco prueba causalidad.
