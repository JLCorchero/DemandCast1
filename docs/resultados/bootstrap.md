# Bootstrap de la diferencia entre modelos

Intervalos de confianza bootstrap pareados de la diferencia de WAPE y de coste en € entre modelos, para saber si las mejoras son reales o ruido de muestreo. Se genera a partir de `predictions.parquet`, `quantile_predictions.parquet` y `sales_daily` en solo lectura; no reentrena modelos. No se edita a mano.

- Fecha de generación: 2026-12-05
- Para regenerarlo: `uv run python -m demandcast.evaluation.informe_bootstrap`. Si faltan resultados, ejecuta antes `uv run python -m demandcast.evaluation.ejecutar_cuantiles`.
- 10.000 remuestreos por esquema, `numpy.random.default_rng(42)` en cada llamada, IC percentil al 95 % (percentiles 2,5 y 97,5).

Siempre pareado: los mismos índices remuestreados sirven a los dos modelos de cada pareja, así que la diferencia mide solo lo que separa a los modelos y no el azar del muestreo común. Esquemas:

- **Por series (cifra principal)**: se remuestrean con reemplazo las 3.049 series completas (en las 4 ventanas). La serie es la unidad de decisión de reposición. En cada remuestreo, la WAPE de cada ventana es Σ ponderada |e| / Σ ponderada real, se promedian las ventanas (D4) y el coste es el medio por ventana.
- **Por bloques semanales (contraste)**: se remuestrean con reemplazo las 16 semanas (4 ventanas × 4 semanas del horizonte), lo que recoge choques comunes a todas las series. Las ventanas pierden su identidad, así que la WAPE es la **agregada** Σ|e| / Σ real de las semanas elegidas y el coste por ventana es Σ coste / 4. Con solo 16 semanas el contraste es grueso.

Métricas: diferencia de WAPE en puntos (negativa = el primero mejora) y ahorro en € por ventana de 28 días con los supuestos C3 de `coste.py` (positivo = el primero ahorra; supuestos, no datos de Walmart). La tercera pareja es solo de coste: la WAPE de un cuantil alto no es comparable. Veredicto: «mejora real» si el IC no contiene 0 a favor del primero, «no concluyente» si lo contiene y «empeora» si no lo contiene en contra.

## Tabla principal

| Pareja (primero − segundo) | Métrica | Estimación puntual | IC 95 % por series | IC 95 % por bloques | Gana (series) | Gana (bloques) | Veredicto (series) | Veredicto (bloques) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lightgbm_direct` − `moving_average_28` | Δ WAPE (puntos) | -0,023 | [-0,027; -0,019] | [-0,029; -0,018] | 100,0 % | 100,0 % | mejora real | mejora real |
| `lightgbm_direct` − `moving_average_28` | Ahorro por ventana (€) | 2.176 € | [1.650 €; 2.783 €] | [1.106 €; 3.181 €] | 100,0 % | 100,0 % | mejora real | mejora real |
| `lightgbm_lag28` − `moving_average_28` | Δ WAPE (puntos) | -0,005 | [-0,011; 0,000] | [-0,014; 0,003] | 97,2 % | 89,7 % | no concluyente | no concluyente |
| `lightgbm_lag28` − `moving_average_28` | Ahorro por ventana (€) | 853 € | [242 €; 1.447 €] | [134 €; 1.550 €] | 99,6 % | 99,1 % | mejora real | mejora real |
| `lightgbm_quantile pedido + CQR` − `lightgbm_direct` | Ahorro por ventana (€) | 19.852 € | [18.644 €; 21.095 €] | [19.184 €; 20.574 €] | 100,0 % | 100,0 % | mejora real | mejora real |

Estimaciones puntuales con la definición de cada esquema (casi iguales):

| Pareja | Métrica | Definición por series (media de las WAPE por ventana, D4) | Definición por bloques (WAPE agregada) |
| :--- | ---: | ---: | ---: |
| `lightgbm_direct` − `moving_average_28` | Δ WAPE (puntos) | -0,023 | -0,023 |
| `lightgbm_direct` − `moving_average_28` | Ahorro por ventana (€) | 2.176 € | 2.176 € |
| `lightgbm_lag28` − `moving_average_28` | Δ WAPE (puntos) | -0,005 | -0,006 |
| `lightgbm_lag28` − `moving_average_28` | Ahorro por ventana (€) | 853 € | 853 € |
| `lightgbm_quantile pedido + CQR` − `lightgbm_direct` | Ahorro por ventana (€) | 19.852 € | 19.852 € |

## En relativo

Diferencia de WAPE sobre la WAPE del segundo modelo y ahorro sobre su coste, remuestreo a remuestreo.

| Pareja (primero − segundo) | Métrica | Estimación puntual | IC 95 % por series | IC 95 % por bloques |
| :--- | ---: | ---: | ---: | ---: |
| `lightgbm_direct` − `moving_average_28` | Δ WAPE relativa | -3,1 % | [-3,6 %; -2,5 %] | [-3,8 %; -2,4 %] |
| `lightgbm_direct` − `moving_average_28` | Ahorro relativo | 3,3 % | [2,5 %; 4,1 %] | [1,7 %; 4,7 %] |
| `lightgbm_lag28` − `moving_average_28` | Δ WAPE relativa | -0,7 % | [-1,4 %; 0,0 %] | [-1,9 %; 0,4 %] |
| `lightgbm_lag28` − `moving_average_28` | Ahorro relativo | 1,3 % | [0,4 %; 2,1 %] | [0,2 %; 2,3 %] |
| `lightgbm_quantile pedido + CQR` − `lightgbm_direct` | Ahorro relativo | 30,7 % | [29,4 %; 32,0 %] | [30,1 %; 31,4 %] |

## Conclusiones

- `lightgbm_direct` frente a `moving_average_28` (Δ WAPE -0,023, ahorro 2.176 € por ventana): la mejora es real según los dos esquemas y las dos métricas.
- `lightgbm_lag28` frente a `moving_average_28` (Δ WAPE -0,005, ahorro 853 € por ventana): la mejora depende del esquema y la métrica (Δ WAPE (puntos) por series: no concluyente; Δ WAPE (puntos) por bloques: no concluyente; Ahorro por ventana (€) por series: mejora real; Ahorro por ventana (€) por bloques: mejora real).
- Pedir el cuantil calibrado de cada categoría frente a `lightgbm_direct` (ahorro 19.852 € por ventana): ahorra de verdad según los dos esquemas.
- Con tan pocas semanas el contraste por bloques es grueso; la principal es la de las series. Los intervalos miden la incertidumbre de muestreo de estas cuatro ventanas, no la de futuras ventanas con otros supuestos de coste.
