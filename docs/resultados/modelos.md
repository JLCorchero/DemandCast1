# Resultados de los modelos

Resultados del backtesting temporal de tres baselines y dos LightGBM en cuatro ventanas de 28 días. Se genera a partir de `metrics.parquet` y `predictions.parquet` (ya ejecutados), `sales_daily` en solo lectura y los últimos runs de MLflow; no reentrena ni vuelve a evaluar modelos. No se edita a mano.

- Fecha de generación: 2026-11-20
- Para regenerarlo: `uv run python -m demandcast.evaluation.informe_modelos`. Si faltan resultados, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_backtesting`.

Definiciones:

- **WAPE** = Σ|real − previsión| / Σ real; **MAE** = media de |real − previsión|; **RMSE** = raíz de la media de (real − previsión)².
- **Cifra principal (D4)**: media aritmética de las WAPE por ventana, no la WAPE combinada.
- **Fallback (D2)**: series sin historia suficiente en el origen, previstas con la media de los días disponibles (0 si no hay ninguno).
- Los días sin venta real observada no entran en las métricas adicionales (D6).

Modelos:

- `naive`: repite la última venta observada antes del origen.
- `seasonal_naive_7`: repite las ventas de la última semana.
- `moving_average_28`: media de las ventas de los últimos 28 días.
- `lightgbm_lag28`: LightGBM global con features de lags ≥ 28 días.
- `lightgbm_direct`: LightGBM global con features calculadas en el origen y el día del horizonte `h`; entrena con 52 orígenes anteriores al origen.

## Tabla principal

WAPE por ventana y media de las métricas por ventana, de mejor a peor media de WAPE.

| Modelo | WAPE W1 | WAPE W2 | WAPE W3 | WAPE W4 | Media WAPE | Media MAE | Media RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_direct | 0,735 | 0,727 | 0,724 | 0,715 | 0,725 | 1,083 | 2,159 |
| lightgbm_lag28 | 0,761 | 0,745 | 0,736 | 0,729 | 0,743 | 1,109 | 2,188 |
| moving_average_28 | 0,747 | 0,753 | 0,745 | 0,748 | 0,748 | 1,118 | 2,280 |
| seasonal_naive_7 | 0,873 | 0,869 | 0,888 | 0,868 | 0,875 | 1,306 | 2,778 |
| naive | 1,091 | 1,112 | 0,932 | 0,999 | 1,034 | 1,542 | 3,309 |

## Sin las series con fallback (D2)

| Modelo | WAPE W1 | WAPE W2 | WAPE W3 | WAPE W4 | Media WAPE | Media MAE | Media RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_direct | 0,735 | 0,727 | 0,724 | 0,715 | 0,725 | 1,083 | 2,159 |
| lightgbm_lag28 | 0,761 | 0,745 | 0,736 | 0,729 | 0,743 | 1,109 | 2,188 |
| moving_average_28 | 0,747 | 0,753 | 0,745 | 0,748 | 0,748 | 1,118 | 2,280 |
| seasonal_naive_7 | 0,873 | 0,869 | 0,888 | 0,868 | 0,875 | 1,306 | 2,778 |
| naive | 1,091 | 1,112 | 0,932 | 0,999 | 1,034 | 1,542 | 3,309 |

## Mejora frente a la media móvil 28

Diferencia de WAPE de cada LightGBM menos `moving_average_28` (negativo = mejora). La mejora relativa se calcula con las medias D4: (WAPE del modelo − WAPE de referencia) / WAPE de referencia.

| Modelo | Δ WAPE W1 | Δ WAPE W2 | Δ WAPE W3 | Δ WAPE W4 | Δ media WAPE | Mejora media | Gana (x/4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_lag28 | 0,014 | -0,007 | -0,010 | -0,019 | -0,005 | -0,724 % | 3/4 |
| lightgbm_direct | -0,012 | -0,025 | -0,021 | -0,033 | -0,023 | -3,057 % | 4/4 |

## WAPE por semana del horizonte

Semana = ⌈(día − origen)/7⌉, de 1 a 4. Cada celda es la media de las WAPE de esa semana en las cuatro ventanas, uniendo predicciones y ventas reales solo en días con real.

| Modelo | Semana 1 | Semana 2 | Semana 3 | Semana 4 |
| :--- | ---: | ---: | ---: | ---: |
| lightgbm_direct | 0,698 | 0,731 | 0,732 | 0,741 |
| lightgbm_lag28 | 0,735 | 0,746 | 0,744 | 0,747 |
| moving_average_28 | 0,728 | 0,743 | 0,756 | 0,767 |
| naive | 0,998 | 1,030 | 1,041 | 1,068 |
| seasonal_naive_7 | 0,843 | 0,878 | 0,882 | 0,897 |

## Por categoría (`cat_id`)

Media de las WAPE de las ventanas en las que aparece el grupo, por modelo; `Ventanas` indica cuántas son y `n_obs medio`, las observaciones evaluadas por ventana.

| Categoría | WAPE lightgbm_direct | WAPE lightgbm_lag28 | WAPE moving_average_28 | WAPE seasonal_naive_7 | WAPE naive | Ventanas | n_obs medio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FOODS | 0,659 | 0,680 | 0,686 | 0,799 | 0,960 | 4 | 40.233 |
| HOBBIES | 0,968 | 0,971 | 0,973 | 1,158 | 1,295 | 4 | 15.820 |
| HOUSEHOLD | 0,799 | 0,814 | 0,820 | 0,955 | 1,119 | 4 | 29.316 |

## Por departamento (`dept_id`)

Media de las WAPE de las ventanas en las que aparece el grupo, por modelo; `Ventanas` indica cuántas son y `n_obs medio`, las observaciones evaluadas por ventana.

| Departamento | WAPE lightgbm_direct | WAPE lightgbm_lag28 | WAPE moving_average_28 | WAPE seasonal_naive_7 | WAPE naive | Ventanas | n_obs medio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FOODS_1 | 0,867 | 0,883 | 0,862 | 1,048 | 1,113 | 4 | 6.048 |
| FOODS_2 | 0,783 | 0,797 | 0,812 | 0,952 | 1,111 | 4 | 11.144 |
| FOODS_3 | 0,599 | 0,621 | 0,629 | 0,726 | 0,903 | 4 | 23.041 |
| HOBBIES_1 | 0,926 | 0,931 | 0,936 | 1,121 | 1,260 | 4 | 11.648 |
| HOBBIES_2 | 1,472 | 1,437 | 1,405 | 1,607 | 1,702 | 4 | 4.172 |
| HOUSEHOLD_1 | 0,701 | 0,715 | 0,732 | 0,863 | 1,023 | 4 | 14.896 |
| HOUSEHOLD_2 | 1,151 | 1,171 | 1,140 | 1,288 | 1,466 | 4 | 14.420 |

## Por clase de demanda ADI/CV² (`demand_class`)

Media de las WAPE de las ventanas en las que aparece el grupo, por modelo; `Ventanas` indica cuántas son y `n_obs medio`, las observaciones evaluadas por ventana.

| Clase | WAPE lightgbm_direct | WAPE lightgbm_lag28 | WAPE moving_average_28 | WAPE seasonal_naive_7 | WAPE naive | Ventanas | n_obs medio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| erratic | 0,624 | 0,665 | 0,657 | 0,770 | 0,931 | 4 | 2.268 |
| intermittent | 0,863 | 0,877 | 0,874 | 1,014 | 1,167 | 4 | 61.460 |
| lumpy | 0,881 | 0,905 | 0,897 | 1,060 | 1,233 | 4 | 15.036 |
| sin_clase | 0,977 | 1,127 | 0,836 | 0,941 | 0,952 | 4 | 25 |
| smooth | 0,444 | 0,454 | 0,486 | 0,571 | 0,728 | 4 | 6.580 |

## Por serie: `lightgbm_direct` frente a `moving_average_28`

Porcentaje de series en las que el directo tiene menos error absoluto total (Σ|e|) en la ventana; los empates no cuentan como victoria.

Por ventana:

| Ventana | Series ganadas | % de series |
| :--- | ---: | ---: |
| W1 | 1592 de 3049 | 52,214 % |
| W2 | 1661 de 3049 | 54,477 % |
| W3 | 1629 de 3049 | 53,427 % |
| W4 | 1744 de 3049 | 57,199 % |
| Media | n/d | 54,329 % |

Media de las tasas por ventana, por categoría:

| Categoría | % de series ganadas |
| :--- | ---: |
| FOODS | 58,629 % |
| HOBBIES | 47,743 % |
| HOUSEHOLD | 51,982 % |

## Sesgo de las previsiones

Σ previsión / Σ real por modelo: menos de 1 indica infraprevisión; más de 1, sobreprevisión.

| Modelo | W1 | W2 | W3 | W4 | Media |
| :--- | ---: | ---: | ---: | ---: | ---: |
| lightgbm_direct | 0,935 | 0,972 | 1,027 | 0,949 | 0,971 |
| lightgbm_lag28 | 0,964 | 0,983 | 1,009 | 0,949 | 0,976 |
| moving_average_28 | 0,961 | 0,981 | 0,979 | 0,955 | 0,969 |
| naive | 1,375 | 1,386 | 1,022 | 1,277 | 1,265 |
| seasonal_naive_7 | 0,931 | 0,955 | 0,984 | 0,944 | 0,953 |

## Importancia de las features (gain)

Top 10 por cuota media: el gain de cada feature se divide por el gain total de su ventana y se promedia esa cuota en las cuatro ventanas.

### lightgbm_direct

| Posición | Feature | Cuota media de gain |
| :--- | ---: | ---: |
| 1 | mean_28 | 45,210 % |
| 2 | mean_56 | 20,522 % |
| 3 | item_id | 16,486 % |
| 4 | mean_7 | 10,124 % |
| 5 | same_wday_mean_4 | 1,280 % |
| 6 | wday | 1,248 % |
| 7 | std_28 | 1,131 % |
| 8 | days_since_last_sale | 0,921 % |
| 9 | dept_id | 0,380 % |
| 10 | h | 0,370 % |

### lightgbm_lag28

| Posición | Feature | Cuota media de gain |
| :--- | ---: | ---: |
| 1 | rmean_56_lag28 | 42,415 % |
| 2 | rmean_28_lag28 | 27,809 % |
| 3 | item_id | 12,406 % |
| 4 | rmean_7_lag28 | 9,566 % |
| 5 | rstd_28_lag28 | 1,754 % |
| 6 | wday | 1,359 % |
| 7 | lag_28 | 0,806 % |
| 8 | dept_id | 0,749 % |
| 9 | sell_price | 0,700 % |
| 10 | days_since_launch | 0,542 % |

## Limitaciones

- Solo se ha evaluado una configuración fija de hiperparámetros, sin ajuste.
- Las diferencias entre modelos todavía no tienen contraste estadístico: el bootstrap corresponde a la fase 4.
- El peso de `item_id` en la importancia sugiere memorización por serie; el modelo no debería generalizarse a productos nuevos sin evaluarlos aparte.
