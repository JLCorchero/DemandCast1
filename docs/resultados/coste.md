# Coste de negocio de las previsiones

Traducción a euros del error de los cinco modelos en las cuatro ventanas de 28 días (tienda CA_1, categorías FOODS, HOUSEHOLD y HOBBIES). Se genera a partir de `predictions.parquet` y `sales_daily` en solo lectura; no reentrena modelos. No se edita a mano.

- Fecha de generación: 2026-11-22
- Para regenerarlo: `uv run python -m demandcast.evaluation.informe_coste`. Si faltan resultados, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_backtesting`.

**Los costes son supuestos aprobados para el proyecto (C1-C4), no datos de Walmart.**

Fórmula (C3, por día y serie, sin compensar errores entre días):

`coste = c_rotura × max(real − previsión, 0) + c_sobra × max(previsión − real, 0)`

con `c_rotura` = margen bruto × `sell_price` del día y `c_sobra` = tasa de merma y almacenaje × `sell_price` del día. Precio y categoría son los del día predicho. Solo entran los días con venta real (D6).

| Categoría | Margen de rotura (C1) | Tasa de sobrestock (C2) | Cociente | Motivo |
| :--- | ---: | ---: | ---: | ---: |
| FOODS | 30,0 % | 10,0 % | 3,0 | margen bruto típico de la alimentación; la merma por caducidad es alta |
| HOUSEHOLD | 35,0 % | 3,0 % | 11,7 | margen bruto típico del hogar; producto no perecedero, merma baja |
| HOBBIES | 40,0 % | 3,0 % | 13,3 | margen bruto típico de ocio y papelería; producto no perecedero, merma baja |

## Tabla principal

Coste total por ventana (28 días, toda la tienda) y media de las cuatro ventanas (cifra principal, como D4), con su reparto en rotura y sobrestock. De menor a mayor coste medio.

| Modelo | Coste W1 | Coste W2 | Coste W3 | Coste W4 | Coste medio | Rotura (media) | Sobrestock (media) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_direct | 63.526 € | 63.289 € | 63.300 € | 68.492 € | 64.652 € | 54.855 € | 9.797 € |
| lightgbm_lag28 | 64.437 € | 64.464 € | 64.963 € | 70.030 € | 65.974 € | 55.883 € | 10.090 € |
| moving_average_28 | 63.847 € | 64.736 € | 67.615 € | 71.102 € | 66.825 € | 56.706 € | 10.119 € |
| naive | 69.946 € | 70.708 € | 80.984 € | 75.360 € | 74.249 € | 56.056 € | 18.194 € |
| seasonal_naive_7 | 74.999 € | 74.913 € | 78.820 € | 82.235 € | 77.742 € | 66.143 € | 11.598 € |

## Ahorro frente a `moving_average_28`

Ahorro = coste de la media móvil − coste del modelo (positivo = ahorra). El porcentaje es sobre el coste medio de la media móvil. `Anualizado` = ahorro medio por ventana × 365/28: es una extrapolación simple.

| Modelo | Ahorro W1 | Ahorro W2 | Ahorro W3 | Ahorro W4 | Ahorro medio | Ahorro medio (%) | Ahorra (x/4) | Anualizado |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_direct | 321 € | 1.447 € | 4.315 € | 2.610 € | 2.173 € | 3,3 % | 4/4 | 28.331 € |
| lightgbm_lag28 | -590 € | 272 € | 2.651 € | 1.072 € | 851 € | 1,3 % | 3/4 | 11.098 € |
| naive | -6.098 € | -5.972 € | -13.369 € | -4.258 € | -7.424 € | -11,1 % | 0/4 | -96.781 € |
| seasonal_naive_7 | -11.151 € | -10.177 € | -11.205 € | -11.133 € | -10.917 € | -16,3 % | 0/4 | -142.306 € |

## Por categoría

Coste medio por ventana de cada modelo y su reparto.

| Categoría | Modelo | Coste medio | Rotura (media) | Sobrestock (media) |
| :--- | ---: | ---: | ---: | ---: |
| FOODS | lightgbm_direct | 32.760 € | 25.349 € | 7.411 € |
| FOODS | lightgbm_lag28 | 33.593 € | 25.946 € | 7.647 € |
| FOODS | moving_average_28 | 33.895 € | 26.154 € | 7.741 € |
| FOODS | naive | 39.868 € | 25.693 € | 14.175 € |
| FOODS | seasonal_naive_7 | 39.609 € | 30.739 € | 8.870 € |
| HOBBIES | lightgbm_direct | 12.581 € | 11.699 € | 882 € |
| HOBBIES | lightgbm_lag28 | 12.640 € | 11.744 € | 896 € |
| HOBBIES | moving_average_28 | 12.858 € | 11.980 € | 879 € |
| HOBBIES | naive | 14.141 € | 12.798 € | 1.343 € |
| HOBBIES | seasonal_naive_7 | 15.203 € | 14.197 € | 1.006 € |
| HOUSEHOLD | lightgbm_direct | 19.311 € | 17.807 € | 1.504 € |
| HOUSEHOLD | lightgbm_lag28 | 19.741 € | 18.193 € | 1.548 € |
| HOUSEHOLD | moving_average_28 | 20.072 € | 18.572 € | 1.500 € |
| HOUSEHOLD | naive | 20.240 € | 17.564 € | 2.676 € |
| HOUSEHOLD | seasonal_naive_7 | 22.929 € | 21.207 € | 1.722 € |

## Sensibilidad al cociente rotura/sobra (C4)

Se mantiene el margen de rotura de cada categoría (C1) y la tasa de sobrestock pasa a ser margen / cociente, con el mismo cociente en todas las categorías. Coste medio por ventana.

| Escenario | naive | seasonal_naive_7 | moving_average_28 | lightgbm_lag28 | lightgbm_direct | Ranking (menor a mayor coste) | Ganador | Cambia |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supuestos C1-C2 | 74.249 € | 77.742 € | 66.825 € | 65.974 € | 64.652 € | lightgbm_direct < lightgbm_lag28 < moving_average_28 < naive < seasonal_naive_7 | lightgbm_direct | no |
| Cociente 1 | 147.704 € | 126.261 € | 109.141 € | 108.822 € | 106.392 € | lightgbm_direct < lightgbm_lag28 < moving_average_28 < seasonal_naive_7 < naive | lightgbm_direct | no |
| Cociente 3 | 86.605 € | 86.183 € | 74.184 € | 73.530 € | 72.034 € | lightgbm_direct < lightgbm_lag28 < moving_average_28 < seasonal_naive_7 < naive | lightgbm_direct | no |
| Cociente 5 | 74.385 € | 78.167 € | 67.193 € | 66.471 € | 65.162 € | lightgbm_direct < lightgbm_lag28 < moving_average_28 < naive < seasonal_naive_7 | lightgbm_direct | no |
| Cociente 10 | 65.221 € | 72.155 € | 61.949 € | 61.177 € | 60.008 € | lightgbm_direct < lightgbm_lag28 < moving_average_28 < naive < seasonal_naive_7 | lightgbm_direct | no |

## Conclusiones

- El modelo de menor coste es `lightgbm_direct`, con 64.652 € por ventana de 28 días: ahorra 2.173 € (3,3 %) frente a `moving_average_28` (66.825 €); ahorra en 4 de 4 ventanas y, como extrapolación simple, 28.331 € al año.
- En `lightgbm_direct` domina la rotura: la rotura es el 84,8 % del coste y el sobrestock el 15,2 %.
- El ganador (`lightgbm_direct`) **no cambia** en ningún escenario de la sensibilidad C4 (cocientes 1, 3, 5, 10): la conclusión es robusta a esos supuestos.
- Observación prudente: con un cociente rotura/sobra mayor que 1, la previsión que minimiza el coste esperado no es la media sino un cuantil alto de la demanda, y todas las previsiones de este proyecto son de media. Esto se retomará con los cuantiles.
