# Explicación SHAP del modelo de media

Explicación SHAP (TreeSHAP) del modelo de media final `lightgbm_direct` sobre las 85.372 filas del futuro (d_1942-d_1969). Se genera a partir de los artefactos de `artifacts/forecast/` (boosters, features del futuro y `metadata.json`), sin la base DuckDB, sin reentrenar y sin MLflow. No se edita a mano.

- Fecha de generación: 2026-11-24
- Para regenerarlo: `uv run python -m demandcast.evaluation.informe_shap`. Si faltan los artefactos, ejecuta antes `uv run python -m demandcast.models.entrenamiento_final`.
- `model_version`: b7d1819-dirty
- Origen de `metadata.json`: 2016-05-22 (d_1941)

## Cómo leerlo

- Los φ están en **escala log** (el modelo de media es Tweedie): `base_value + Σφ = log(media)` y `exp(raw_score)` es la media prevista. El `base_value` es la media del modelo sin features (en log).
- El **factor** `exp(φ)` traduce cada φ a la escala de la previsión: p. ej. 0,85 significa «baja la previsión un 15 %».
- SHAP explica el **modelo**, no causalidad: una feature puede tener φ alto por estar correlacionada con la causa real. Las features correlacionadas (`mean_7`/`mean_28`/`mean_56`) se reparten el mérito entre ellas.
- Los φ explican el **modelo de media**, no los cuantiles ni el pedido de la 5.4.

## Comprobaciones

| Comprobación | Valor |
| :--- | ---: |
| Filas del futuro (d_1942-d_1969) | 85.372 |
| Series | 3.049 |
| Aditividad (máx. \|base + Σφ − raw_score\|) | 3.642e-14 |
| Nativo − shap.TreeExplainer (máx., 1.000 filas) | 0.000e+00 |
| exp(raw_score) − mean de predict_from_artifacts (máx.) | 0.000e+00 |

## Importancia global

Las 26 features por media de |φ|, su % del total y la posición según la ganancia (`booster.feature_importance("gain")`) para contrastar las dos.

| Posición (\|φ\|) | Feature | Media \|φ\| | % del total | Posición por gain |
| :--- | ---: | ---: | ---: | ---: |
| 1 | mean_28 | 0,373 | 24,2 % | 1 |
| 2 | item_id | 0,252 | 16,4 % | 3 |
| 3 | mean_7 | 0,155 | 10,1 % | 4 |
| 4 | mean_56 | 0,129 | 8,4 % | 2 |
| 5 | wday | 0,125 | 8,1 % | 6 |
| 6 | days_since_last_sale | 0,124 | 8,0 % | 8 |
| 7 | dept_id | 0,063 | 4,1 % | 9 |
| 8 | std_28 | 0,052 | 3,4 % | 7 |
| 9 | days_since_launch | 0,038 | 2,5 % | 13 |
| 10 | zero_share_28 | 0,032 | 2,1 % | 14 |
| 11 | day_of_month | 0,031 | 2,0 % | 15 |
| 12 | same_wday_mean_4 | 0,028 | 1,8 % | 5 |
| 13 | h | 0,025 | 1,6 % | 10 |
| 14 | week_of_year | 0,025 | 1,6 % | 11 |
| 15 | sell_price | 0,020 | 1,3 % | 12 |
| 16 | event_name_1 | 0,014 | 0,9 % | 16 |
| 17 | price_rel_max | 0,012 | 0,8 % | 18 |
| 18 | month | 0,010 | 0,6 % | 17 |
| 19 | cat_id | 0,008 | 0,5 % | 23 |
| 20 | last_sales | 0,007 | 0,5 % | 19 |
| 21 | snap_ca | 0,007 | 0,5 % | 24 |
| 22 | history_days | 0,005 | 0,4 % | 22 |
| 23 | same_wday_last | 0,002 | 0,1 % | 21 |
| 24 | price_change_pct | 0,001 | 0,0 % | 20 |
| 25 | event_type_1 | 0,000 | 0,0 % | 25 |
| 26 | is_event | 0,000 | 0,0 % | 26 |

## Por familia de features

Cuota de la media de |φ| de cada familia. Cada feature pertenece a exactamente una.

| Familia | Features | Cuota de la media de \|φ\| |
| :--- | ---: | ---: |
| Ventas hasta el origen | 10 | 58,9 % |
| Identidad del producto | 3 | 21,0 % |
| Calendario | 5 | 12,8 % |
| Antigüedad | 1 | 2,5 % |
| Precio | 3 | 2,1 % |
| Horizonte | 1 | 1,6 % |
| Eventos | 3 | 1,0 % |

## Por categoría

Top 5 features por media de |φ| en cada categoría.

### FOODS

| Posición | Feature | Media \|φ\| |
| :--- | ---: | ---: |
| 1 | mean_28 | 0,381 |
| 2 | item_id | 0,261 |
| 3 | mean_7 | 0,171 |
| 4 | mean_56 | 0,129 |
| 5 | days_since_last_sale | 0,128 |

### HOUSEHOLD

| Posición | Feature | Media \|φ\| |
| :--- | ---: | ---: |
| 1 | mean_28 | 0,353 |
| 2 | item_id | 0,232 |
| 3 | mean_7 | 0,138 |
| 4 | wday | 0,130 |
| 5 | mean_56 | 0,124 |

### HOBBIES

| Posición | Feature | Media \|φ\| |
| :--- | ---: | ---: |
| 1 | mean_28 | 0,389 |
| 2 | item_id | 0,267 |
| 3 | mean_7 | 0,146 |
| 4 | mean_56 | 0,136 |
| 5 | wday | 0,122 |

## Dependencia de las 3 features numéricas principales

Media de φ por quintiles de la feature (o por valor si tiene ≤ 10 valores distintos).

### mean_28

![Dependencia de mean_28](shap/dependencia_mean_28.png)

| Tramo | Nº de filas | Media φ | Factor exp |
| :--- | ---: | ---: | ---: |
| (-0,001; 0,286] | 17.500 | -0,526 | 0,591 |
| (0,286; 0,571] | 16.828 | -0,280 | 0,756 |
| (0,571; 1,000] | 16.912 | -0,035 | 0,965 |
| (1,000; 1,929] | 17.500 | 0,250 | 1,284 |
| (1,929; 59,000] | 16.632 | 0,737 | 2,089 |

### mean_7

![Dependencia de mean_7](shap/dependencia_mean_7.png)

| Tramo | Nº de filas | Media φ | Factor exp |
| :--- | ---: | ---: | ---: |
| (-0,001; 0,286] | 24.528 | -0,179 | 0,836 |
| (0,286; 0,571] | 14.252 | -0,105 | 0,901 |
| (0,571; 1,000] | 15.036 | -0,022 | 0,978 |
| (1,000; 1,857] | 14.560 | 0,086 | 1,090 |
| (1,857; 52,857] | 16.996 | 0,323 | 1,381 |

### mean_56

![Dependencia de mean_56](shap/dependencia_mean_56.png)

| Tramo | Nº de filas | Media φ | Factor exp |
| :--- | ---: | ---: | ---: |
| (-0,001; 0,286] | 17.920 | -0,164 | 0,849 |
| (0,286; 0,571] | 16.296 | -0,061 | 0,940 |
| (0,571; 1,000] | 17.304 | 0,014 | 1,014 |
| (1,000; 1,839] | 16.856 | 0,078 | 1,081 |
| (1,839; 54,911] | 16.996 | 0,244 | 1,276 |

## `item_id` (¿memorización?)

Cuota de `item_id` en la media de |φ|: **16,4 %**.

Productos con φ medio de `item_id` > 0: **1.942**; con φ medio < 0: **1.107**.

Los 5 productos con mayor φ medio de `item_id`:

| Producto | Media φ de item_id | mean_28 | Media prevista |
| :--- | ---: | ---: | ---: |
| FOODS_3_524 | 1,757 | 0,000 | 6,334 |
| FOODS_3_024 | 1,614 | 0,000 | 5,759 |
| FOODS_3_090 | 1,437 | 59,000 | 57,013 |
| FOODS_1_021 | 1,363 | 0,464 | 3,084 |
| FOODS_3_404 | 1,240 | 0,000 | 3,142 |

Los 5 productos con menor φ medio de `item_id`:

| Producto | Media φ de item_id | mean_28 | Media prevista |
| :--- | ---: | ---: | ---: |
| HOBBIES_1_210 | -2,899 | 0,000 | 0,001 |
| FOODS_3_054 | -2,238 | 3,643 | 0,445 |
| FOODS_3_345 | -1,818 | 0,036 | 0,070 |
| HOBBIES_2_013 | -1,742 | 0,143 | 0,029 |
| FOODS_3_732 | -1,551 | 3,357 | 1,034 |

## Dos ejemplos por producto

### FOODS

Serie con mayor Σ `mean` de FOODS: `FOODS_3_090_CA_1_evaluation`.

Las 8 primeras features de su `summary` (por media de |φ|):

| Feature | Valor (h = 1) | Media φ | Factor exp | Media \|φ\| |
| :--- | ---: | ---: | ---: | ---: |
| item_id | FOODS_3_090 | 1,437 | 4,208 | 1,437 |
| mean_28 | 59.0 | 1,126 | 3,084 | 1,126 |
| mean_56 | 54.910713 | 0,693 | 2,000 | 0,693 |
| mean_7 | 52.857143 | 0,661 | 1,937 | 0,661 |
| last_sales | 64.0 | 0,144 | 1,155 | 0,144 |
| days_since_last_sale | 0.0 | 0,141 | 1,152 | 0,141 |
| wday | 3 | 0,005 | 1,005 | 0,130 |
| same_wday_mean_4 | 54.25 | 0,079 | 1,083 | 0,079 |

### HOBBIES

Serie con mayor Σ `mean` de HOBBIES: `HOBBIES_1_048_CA_1_evaluation`.

Las 8 primeras features de su `summary` (por media de |φ|):

| Feature | Valor (h = 1) | Media φ | Factor exp | Media \|φ\| |
| :--- | ---: | ---: | ---: | ---: |
| mean_28 | 16.178572 | 1,348 | 3,850 | 1,348 |
| mean_7 | 17.428572 | 0,610 | 1,841 | 0,610 |
| mean_56 | 15.946428 | 0,522 | 1,685 | 0,522 |
| item_id | HOBBIES_1_048 | 0,373 | 1,452 | 0,373 |
| days_since_last_sale | 0.0 | 0,135 | 1,144 | 0,135 |
| same_wday_mean_4 | 15.5 | 0,131 | 1,139 | 0,131 |
| wday | 3 | 0,001 | 1,001 | 0,100 |
| std_28 | 9.526002 | 0,069 | 1,072 | 0,069 |
