# Resultados de los baselines

Resultados del backtesting de los baselines con origen móvil y ventanas de 28 días. Informe generado a partir de `data/interim/backtesting/metrics.parquet`: no se edita a mano.

- Fecha de generación: 2026-11-20
- Para regenerarlo: `uv run python -m demandcast.evaluation.informe_baselines` (si no existen los resultados, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_backtesting`).

Definiciones:

- **WAPE** = Σ|real − previsión| / Σ real, sobre todas las series y días de la ventana.
- **MAE** = media de |real − previsión| y **RMSE** = raíz de la media de (real − previsión)².
- **Cifra principal (D4)**: media aritmética de las 4 WAPE por ventana; no es la WAPE combinada de todas las ventanas.
- **Series con fallback (D2)**: series sin historia suficiente en el origen, cuya previsión es la media de los días disponibles (0 si no hay ninguno).

## Todas las series

WAPE de cada ventana, media de las WAPE y media de MAE y de RMSE, de mejor a peor media de WAPE.

| Modelo | WAPE W1 | WAPE W2 | WAPE W3 | WAPE W4 | Media WAPE | Media MAE | Media RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_average_28 | 0,747 | 0,753 | 0,745 | 0,748 | 0,748 | 1,118 | 2,280 |
| seasonal_naive_7 | 0,873 | 0,869 | 0,888 | 0,868 | 0,875 | 1,306 | 2,778 |
| naive | 1,091 | 1,112 | 0,932 | 0,999 | 1,034 | 1,542 | 3,309 |

## Sin las series con fallback (D2)

La misma tabla sin las series con fallback.

| Modelo | WAPE W1 | WAPE W2 | WAPE W3 | WAPE W4 | Media WAPE | Media MAE | Media RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_average_28 | 0,747 | 0,753 | 0,745 | 0,748 | 0,748 | 1,118 | 2,280 |
| seasonal_naive_7 | 0,873 | 0,869 | 0,888 | 0,868 | 0,875 | 1,306 | 2,778 |
| naive | 1,091 | 1,112 | 0,932 | 0,999 | 1,034 | 1,542 | 3,309 |

Observaciones (serie × día) excluidas por modelo y ventana:

- `moving_average_28`: W1 44, W2 28, W3 0, W4 0
- `naive`: W1 16, W2 0, W3 0, W4 0
- `seasonal_naive_7`: W1 16, W2 0, W3 0, W4 0

## Por categoría (`cat_id`)

Media de las WAPE de las ventanas en las que aparece el grupo, para cada modelo; `Ventanas` es el número de esas ventanas y `n_obs medio`, las observaciones (serie × día) evaluadas por ventana.

| Categoría | WAPE moving_average_28 | WAPE seasonal_naive_7 | WAPE naive | Ventanas | n_obs medio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FOODS | 0,686 | 0,799 | 0,960 | 4 | 40.233 |
| HOBBIES | 0,973 | 1,158 | 1,295 | 4 | 15.820 |
| HOUSEHOLD | 0,820 | 0,955 | 1,119 | 4 | 29.316 |

## Por departamento (`dept_id`)

Media de las WAPE de las ventanas en las que aparece el grupo, para cada modelo; `Ventanas` es el número de esas ventanas y `n_obs medio`, las observaciones (serie × día) evaluadas por ventana.

| Departamento | WAPE moving_average_28 | WAPE seasonal_naive_7 | WAPE naive | Ventanas | n_obs medio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FOODS_1 | 0,862 | 1,048 | 1,113 | 4 | 6.048 |
| FOODS_2 | 0,812 | 0,952 | 1,111 | 4 | 11.144 |
| FOODS_3 | 0,629 | 0,726 | 0,903 | 4 | 23.041 |
| HOBBIES_1 | 0,936 | 1,121 | 1,260 | 4 | 11.648 |
| HOBBIES_2 | 1,405 | 1,607 | 1,702 | 4 | 4.172 |
| HOUSEHOLD_1 | 0,732 | 0,863 | 1,023 | 4 | 14.896 |
| HOUSEHOLD_2 | 1,140 | 1,288 | 1,466 | 4 | 14.420 |

## Por clase de demanda ADI/CV² (`demand_class`)

Media de las WAPE de las ventanas en las que aparece el grupo, para cada modelo; `Ventanas` es el número de esas ventanas y `n_obs medio`, las observaciones (serie × día) evaluadas por ventana.

| Clase | WAPE moving_average_28 | WAPE seasonal_naive_7 | WAPE naive | Ventanas | n_obs medio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| erratic | 0,657 | 0,770 | 0,931 | 4 | 2.268 |
| intermittent | 0,874 | 1,014 | 1,167 | 4 | 61.460 |
| lumpy | 0,897 | 1,060 | 1,233 | 4 | 15.036 |
| sin_clase | 0,836 | 0,941 | 0,952 | 4 | 25 |
| smooth | 0,486 | 0,571 | 0,728 | 4 | 6.580 |
