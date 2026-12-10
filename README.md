# Evaluación Final Transversal · Machine Learning (MLY1101)
## Caso A · Telco Customer Churn
**Grupo 8 — Eduardo Rodriguez · Benjamin Luengo · Diego Iturra**

**Docente: Jazna Meza**

## Resumen ejecutivo
La empresa necesita priorizar clientes en riesgo de abandono para dirigir acciones de retención. En 7.043 registros históricos, 1.869 presentan abandono (26,54%). Se comparan cuatro clasificadores y una segmentación no supervisada. La primera optimización mejora F1, pero Random Forest y XGBoost presentan sobreajuste según la pauta docente (brecha ≥ 3 pp). Una segunda búsqueda reduce las brechas a 2,32 y 1,28 pp. Random Forest corregido obtiene el mayor F1 CV (63,45%) entre los cuatro candidatos elegibles y alcanza 63,07% en prueba: 298 abandonos detectados, 273 falsas alarmas y 76 abandonos no detectados. Se propone para un piloto, sujeto a validación independiente y costos reales. Los tres perfiles comerciales permiten orientar el estudio de estrategias diferenciadas; no prueban causalidad ni retención efectiva.

## 1. Problema, objetivos y KPIs (IE5, IE8, IE12)
**Objetivo:** identificar riesgo de abandono y apoyar decisiones de retención; comparar alternativas supervisadas, optimizar hiperparámetros, estudiar generalización y segmentar clientes. 

| KPI o métrica | Definición y uso |
|---|---|
| Proporción observada de abandono | 1.869/7.043 = 26,54%; no es una tasa mensual o anual. |
| Retención incremental (piloto) | Diferencia de proporción de retenidos entre intervención y control; aún no medida. |
| Costo por cliente retenido (piloto) | Costo incremental / clientes retenidos incrementalmente, si hay mejora positiva. |
| Recall | VP/(VP+FN): proporción de abandonos detectados. |
| Precision | VP/(VP+FP): calidad de alertas. |
| F1 | Media armónica de Precision y Recall, criterio de selección ante desbalance y costos desconocidos. |
| ROC-AUC | Discriminación a través de umbrales; no mide calibración. |

## 2. Fuentes y herramientas (IE1)
Fuente: archivo [Telco Customer Churn](data/Telco_Customer_Churn_Dataset.csv), caso A proporcionado para la asignatura. Describe características demográficas, servicios, facturación, contrato y Churn. No se dispone de fecha de extracción, documentación externa de muestreo ni costos reales. Python y pandas permiten preparar y auditar; scikit-learn y XGBoost implementan los modelos; Matplotlib comunica resultados; Jupyter/Colab permite ejecutar y compartir notebooks. Git permite versionar cambios y GitHub compartir el repositorio con el equipo y la docente. Esta carpeta es la copia reproducible del proyecto; no afirma publicación en un sitio externo.

## 3. CRISP-DM (IE5)
1. Comprensión del negocio: apoyar retención; definir métricas y costos.
2. Comprensión de datos: auditoría, distribución y relaciones exploratorias.
3. Preparación: limpiar, excluir ID, codificar y separar entrenamiento/prueba.
4. Modelado: cuatro clasificadores, ensambles, GridSearchCV y K-Means; regresión complementaria.
5. Evaluación: CV, estabilidad, prueba, matrices, costos y auditoría ética.
6. Despliegue propuesto: piloto controlado y monitoreo; no se desplegó en producción.

## 4. Auditoría, preparación y EDA (IE2, IE3)
- 7.043 filas, 21 columnas; 7.043 customerID únicos, cero duplicados.
- TotalCharges era texto: 11 campos vacíos, todos en clientes con tenure=0. Se convierte a numérico y se imputan a cero bajo el supuesto de no facturación acumulada, no confirmado externamente. Se conservan 7.043 filas y se comprueba ausencia de nulos.
- Churn: 5.174 permanecen (73,46%) y 1.869 abandonan (26,54%).
- Contrato mensual: abandono observado 42,71%; anual 11,27%; dos años 2,83%. Antigüedad baja y cargo mensual alto señalan perfiles que merecen investigación, no causas demostradas.
- Se excluye customerID de los predictores; Churn se codifica 0/1. Quedan 19 predictores. Split 80/20 estratificado con semilla 42: 5.634 entrenamiento (1.495 abandonos), 1.409 prueba (374 abandonos). No se comparten índices.
- Pipeline y ColumnTransformer ajustan codificación y escalado (en logística) dentro de cada fold; los árboles no requieren escalado. OneHotEncoder permite categorías no vistas.

![Abandono por contrato](images/abandono_contrato.png)
![Mapa de calor](images/mapa_calor.png)

## 5. Modelos supervisados y ensambles (IE6, IE10)
| Algoritmo | Justificación |
|---|---|
| Regresión Logística | Referencia de clasificación binaria, simple y relativamente interpretable. |
| Árbol de Decisión | Reglas de decisión y referencia individual para medir el aporte de ensambles. |
| Random Forest | Bagging: muestras bootstrap y selección aleatoria de atributos; árboles independientes, promedio de probabilidades, menor varianza potencial. 150 árboles fijos. |
| XGBoost | Boosting: árboles sucesivos ajustan contribuciones según gradientes de la pérdida; puede reducir sesgo, no necesariamente varianza. |

Los modelos se comparan con los mismos datos, folds, objetivo y métricas; las búsquedas tienen tamaños distintos, por lo que no se afirma igualdad de presupuesto de ajuste ni optimalidad global. Random Forest y XGBoost mejoran respecto al árbol inicial en 6,67 pp y 7,74 pp, respectivamente. La logística inicial sigue siendo una referencia competitiva. En test, las mejoras sobre el árbol optimizado son 1,68 pp y 0,41 pp.

## 6. Optimización (IE9)
GridSearchCV, StratifiedKFold de cinco particiones (shuffle=True, random_state=42), refit=f1, return_train_score=True; 62 combinaciones y 310 evaluaciones fold/configuración, además de los reajustes finales. Se mantienen exactamente las grillas originales de la EP3.
- Logística: C 0,01/0,1/1/10; class_weight normal/equilibrado.
- Árbol: profundidad 3/5/7/10/None; mínimo división 2/10/20; peso normal/equilibrado. None es referencia experimental, sin profundidad máxima; el modelo final sí está limitado.
- RF: profundidad 5/10, mínimo por hoja 1/5, peso normal/equilibrado.
- XGB: 100/200 árboles, profundidad 3/5, aprendizaje 0,05/0,10, peso positivo 1 o 4139/1495≈2,77.

| Modelo | Configuraciones | Selección por F1 CV |
|---|---|---|
| Regresión Logística | 8 | C=0.1, class_weight=balanced |
| Árbol de Decisión | 30 | class_weight=balanced, max_depth=3, min_samples_split=2 |
| Random Forest | 8 | class_weight=balanced, max_depth=10, min_samples_leaf=5 |
| XGBoost | 16 | learning_rate=0.05, max_depth=5, n_estimators=200, scale_pos_weight=2.768561872909699 |

Los pesos compensan el desbalance, no crean clientes. Se usa el umbral predeterminado de clasificación; no se optimizó el umbral.

## 7. Generalización (IE11)
| Modelo | F1 inicial CV | F1 optimizado CV | Brecha inicial | Brecha optimizada | DE CV |
|---|---|---|---|---|---|
| Regresión Logística | 59,31% | 62,96% | 0,92 pp | 0,41 pp | 2,14 pp |
| Árbol de Decisión | 48,09% | 61,94% | 51,59 pp | 0,30 pp | 1,82 pp |
| Random Forest | 54,75% | 62,93% | 44,93 pp | 9,93 pp | 1,88 pp |
| XGBoost | 55,83% | 63,67% | 35,28 pp | 10,79 pp | 1,29 pp |

| Modelo | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| Regresión Logística | 65,16% | 59,31% | 62,06% | 64,87% | 63,41% |
| Árbol de Decisión | 61,06% | 59,74% | 61,84% | 61,80% | 65,24% |
| Random Forest | 64,32% | 59,32% | 62,85% | 64,16% | 64,01% |
| XGBoost | 63,81% | 61,88% | 62,55% | 64,94% | 65,17% |

La brecha es diferencia entre medias de entrenamiento y validación de las cinco particiones, no una comparación train/test. La optimización reduce notablemente las brechas de los árboles y mejora F1 CV. RF y XGB presentan sobreajuste según el criterio indicado por la docente Jazna Meza: una brecha de 3 pp o más. Regresión Logística y Árbol de Decisión cumplen la condición de brecha inferior a 3 pp. Este umbral se aplica como criterio académico, no como regla universal. La DE describe variación entre folds, no un intervalo de confianza. El test no participa en ajuste ni selección de hiperparámetros de esta ejecución; ya se evaluó en EP anteriores, por lo que no constituye una muestra inédita para todo el desarrollo. Se requieren datos futuros separados para validar la recomendación. No se ajusta en función del test.

![Brecha inicial y optimizada](images/brechas_antes_despues.png)

### 7.1. Control adicional del sobreajuste
Se evaluaron 24 configuraciones adicionales (12 por ensamble; 120 evaluaciones configuración-fold) con los mismos datos, particiones y preprocesamiento. Se conservan las 62 configuraciones de la primera búsqueda. Random Forest: profundidad 3/4/5/7, mínimo por hoja 5/10/20, peso equilibrado y 150 árboles. XGBoost: profundidad 2/3/4, 50/100/150/200 árboles, tasa 0,05 y peso positivo 2,77. Se selecciona el mayor F1 CV entre las variantes con brecha estrictamente inferior a 3 pp, sin consultar la prueba.

| Modelo | F1 CV anterior | F1 train corregido | F1 CV corregido | Brecha anterior | Brecha corregida | Configuración seleccionada |
|---|---:|---:|---:|---:|---:|---|
| Random Forest | 62,93% | 65,77% | 63,45% | 9,93 pp | 2,32 pp | profundidad 7; hoja 20; peso equilibrado |
| XGBoost | 63,67% | 64,61% | 63,33% | 10,79 pp | 1,28 pp | profundidad 2; 200 árboles; tasa 0,05; peso 2,77 |

Ambos cumplen el criterio docente. La reducción no garantiza ausencia de sobreajuste en muestras futuras. El F1 CV de RF aumenta 0,52 pp; el de XGB disminuye 0,34 pp. Comparando también Regresión Logística (62,96%) y Árbol (61,94%), RF corregido tiene el mayor F1 CV entre los candidatos elegibles.

![Control de sobreajuste](images/control_sobreajuste.png)

## 8. Prueba y desempeño de la primera optimización (IE8, IE12)
| Modelo | F1 | Recall | Precision | ROC-AUC | VP | FP | FN | VN |
|---|---|---|---|---|---|---|---|---|
| Regresión Logística | 61,76% | 78,61% | 50,87% | 0,8408 | 294 | 284 | 80 | 751 |
| Árbol de Decisión | 62,08% | 78,34% | 51,40% | 0,8144 | 293 | 277 | 81 | 758 |
| Random Forest | 63,76% | 76,20% | 54,81% | 0,8404 | 285 | 235 | 89 | 800 |
| XGBoost | 62,49% | 77,27% | 52,45% | 0,8366 | 289 | 262 | 85 | 773 |

Cada matriz suma 1.409 clientes. FP representa contacto potencial innecesario; FN representa oportunidad de retención no detectada. F1 no mide el costo ni cuántos clientes retuvo la empresa. La diferencia de F1 entre RF y XGB es 1,27 pp; no se ha demostrado superioridad estadística. Las probabilidades no se han calibrado.

![Matrices de confusión](images/matrices_confusion.png)

## 9. Regresión y Feature Engineering (complemento)
Se conserva el ejercicio de estimar MonthlyCharges con Regresión Lineal, excluyendo identificador, Churn, TotalCharges y objetivo. Se contrasta ServiciosActivos; las métricas del notebook muestran si aporta mejora. No sustituye el objetivo de clasificación ni demuestra predicción de cargos futuros.

| Variante | MAE CV | MSE CV | RMSE CV | R² CV |
|---|---|---|---|---|
| Sin Feature Engineering | 0,7848 | 1,0641 | 1,0312 | 0,9988 |
| Con Feature Engineering | 0,7848 | 1,0641 | 1,0312 | 0,9988 |


| Variante | MAE prueba | MSE prueba | RMSE prueba | R² prueba |
|---|---:|---:|---:|---:|
| Sin Feature Engineering | 0,7789 | 1,0273 | 1,0136 | 0,9988 |
| Con Feature Engineering | 0,7789 | 1,0273 | 1,0136 | 0,9988 |

R² de 0,9988 indica que la regresión explica aproximadamente 99,88% de la variabilidad del cargo mensual en prueba, no que tenga 99,88% de exactitud. ServiciosActivos no mejora las métricas redondeadas a cuatro decimales; estima cargos actuales, no futuros.

![Regresión en CV](images/regresion_cv.png)
![Regresión en prueba](images/regresion.png)

## 10. Segmentación (IE7)
El objetivo es descubrir perfiles comerciales para orientar acciones diferenciadas de retención. En la EP3 se utilizaron antigüedad y cargo mensual; la solución definitiva amplía esas dimensiones a cinco variables fundamentadas en el ranking predictivo y la pertinencia comercial, atendiendo a la retroalimentación de la docente.

### 10.1. Selección de variables mediante Feature Importance
Se utiliza Random Forest corregido, seleccionado por F1 CV entre los candidatos con brecha inferior a 3 pp. La importancia por reducción de impureza se agrega a las 19 variables originales, sumando las categorías de cada variable. Se calcula con el modelo ajustado en entrenamiento. No es una medida causal ni garantiza la mejor segmentación.

| Variable elegida | Importancia | Dimensión comercial |
|---|---:|---|
| `Contract` | 26,79% | Tipo de contrato |
| `tenure` | 12,54% | Antigüedad |
| `OnlineSecurity` | 12,11% | Seguridad en línea |
| `PaymentMethod` | 5,05% | Método de pago |
| `MonthlyCharges` | 4,00% | Cargo mensual |

Las cinco representan 60,50% de la importancia del clasificador. Se excluye TotalCharges por su relación con antigüedad (r=0,830) y cargo mensual (r=0,654); ServiciosActivos es derivada de otros servicios. InternetService y TechSupport comparten información de disponibilidad de internet con OnlineSecurity, aunque no son equivalentes: se prioriza una dimensión de servicios para evitar sobrerrepresentarla. La selección combina importancia y diversidad comercial.

![Importancia de variables](images/feature_importance.png)

### 10.2. Preparación, codo y Silhouette
Se agrupan los 5.634 registros de entrenamiento usando StandardScaler para tenure y MonthlyCharges, y OneHotEncoder para Contract, OnlineSecurity y PaymentMethod. Las categorías quedan en 0/1, sin imponer orden; la escala elegida afecta las distancias. Las cinco variables originales se transforman en 12 columnas: dos numéricas, tres de contrato, tres de seguridad en línea y cuatro de método de pago. Se evalúa K=2…8, random_state=42, n_init=10, Silhouette sobre una muestra fija de 2.000 clientes. Churn no se usa para calcular distancias ni elegir K, aunque la selección de variables se orienta por un modelo supervisado.

| K | Silhouette (5 variables) | Inercia |
|---:|---:|---:|
| 2 | 0,2613 | 16275,52 |
| 3 | 0,2878 | 12167,55 |
| 4 | 0,2589 | 10839,64 |
| 5 | 0,2455 | 9818,18 |
| 6 | 0,2337 | 8984,25 |
| 7 | 0,2413 | 8279,45 |
| 8 | 0,2433 | 7827,12 |

Se elige K=3 por el mayor Silhouette (0,2878) dentro del espacio de cinco variables. El índice indica separación limitada y posible solapamiento. La EP3 utilizaba dos variables y tenía un Silhouette de 0,4744; el cambio de espacio de características impide interpretar la diferencia como una comparación directa de calidad. Se adopta la segmentación multidimensional por cobertura comercial y no por superioridad de Silhouette.

![Codo y Silhouette](images/kmeans_cinco.png)
### 10.3. Entrenamiento y visualización mediante PCA
K-Means se ajusta a las 12 columnas transformadas con K=3. Una vez asignados los grupos, se aplica PCA con dos componentes sobre los mismos datos de entrenamiento para visualizar los clientes y sus centroides. La primera componente explica 36,64% de la varianza y la segunda 28,73%, sumando 65,37%. La reducción es exclusivamente visual: no modifica las etiquetas de K-Means ni el Silhouette en 12 dimensiones. La proyección pierde información y puede mostrar solapamientos.

![Proyección PCA de los tres clústeres](images/pca_clusters.png)

### 10.4. Perfiles y acciones propuestas
Churn se incorpora únicamente después de formar los grupos; los porcentajes son históricos, no probabilidades futuras ni efectos causales.

| Grupo | Clientes | Abandonos | Abandono observado | Antigüedad media (meses) | Cargo mensual medio |
|---|---:|---:|---:|---:|---:|
| 0 | 1351 | 103 | 7,62% | 29,99 | 22,72 |
| 1 | 2384 | 1146 | 48,07% | 13,90 | 71,72 |
| 2 | 1899 | 246 | 12,95% | 57,59 | 86,43 |

| Grupo | Contrato predominante | Seguridad predominante | Pago predominante | Acción propuesta |
|---|---|---|---|---|
| 0 | Two year (39,67%) | No internet service (89,86%) | Mailed check (49,22%) | Revisar necesidades básicas sin ofrecer servicios innecesarios. |
| 1 | Month-to-month (93,41%) | No (82,42%) | Electronic check (55,12%) | Priorizar diagnóstico de satisfacción, adecuación del plan y seguridad; probar intervenciones. |
| 2 | Two year (42,13%) | Yes (58,77%) | Bank transfer (automatic) (33,70%) | Explorar fidelización y valor del servicio, sin aplicar descuentos indiscriminados. |

En total se agrupan 5.634 clientes, incluidos 1.495 abandonos. El grupo 1 concentra 1.146 abandonos y presenta el mayor abandono observado (48,07%); es un segmento prioritario para investigar antes de diseñar campañas. No se ha probado la eficacia de las acciones.

![Perfiles numéricos](images/perfiles_cluster.png)
![Abandono observado](images/abandono_cluster.png)

## 11. Ética, privacidad y limitaciones (IE4)
Random Forest de la primera optimización: tasa de falsos positivos de 19,87% en SeniorCitizen=0 y 43,55% en SeniorCitizen=1 (brecha 23,68 pp). El denominador son clientes que realmente permanecen dentro de cada grupo. Las diferencias son alertas de posible impacto desigual, no prueba de discriminación. Revisar tamaños de grupos, tasas de error, características y resultados posteriores; asegurar revisión humana y evitar exclusión automática. Limitar accesos, minimizar datos, excluir identificadores del modelado y proteger registros al compartir. No publicar datos identificables reales. El dataset no contiene historia temporal, costos, resultados de campañas ni representatividad externa confirmada.

![Auditoría por grupo](images/auditoria_etica.png)

## 12. Selección de la solución y piloto (IE12)
### 12.1. Costos de la primera optimización
Costo hipotético = FP + r×FN, donde r es costo relativo de FN respecto de FP. No son pesos chilenos ni beneficio probado.

| Costo FN/FP | Regresión Logística | Árbol de Decisión | Random Forest | XGBoost |
|---|---|---|---|---|
| 1 | 364 | 358 | 324 | 347 |
| 2 | 444 | 439 | 413 | 432 |
| 4 | 604 | 601 | 591 | 602 |
| 6 | 764 | 763 | 769 | 772 |

Random Forest alcanza F1 63,76% y detecta 285 de 374 abandonos con 235 FP. XGBoost detecta 289 con 262 FP; el cruce RF/XGBoost es 6,75 veces, únicamente entre esos dos modelos. En los escenarios 1, 2, 4 y 6, los menores costos corresponden respectivamente a Random Forest, Random Forest, Random Forest, Árbol de Decisión. Esta comparación es la referencia anterior al control adicional del sobreajuste. Al comparar las cuatro funciones de costo para r ≥ 0, Random Forest minimiza el costo si r < 5,25; Árbol de Decisión si 5,25 < r < 7; Regresión Logística si r > 7. En los puntos 5,25 y 7 hay empate entre las alternativas adyacentes. XGBoost no es la alternativa de costo mínimo en este esquema lineal con los errores de esta ejecución. El cruce RF/XGB de 6,75 no equivale al óptimo global. Son escenarios hipotéticos. La recomendación actualizada se presenta en la sección 12.2; esta comparación conserva la evidencia de la primera optimización.

### 12.2. Decisión con el criterio de generalización
La configuración de cada modelo se seleccionó antes de consultar el test. Los resultados de prueba de los cuatro candidatos elegibles son:

| Modelo | F1 | Recall | Precision | ROC-AUC | VP | FP | FN | VN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Regresión Logística | 61,76% | 78,61% | 50,87% | 0,8408 | 294 | 284 | 80 | 751 |
| Árbol de Decisión | 62,08% | 78,34% | 51,40% | 0,8144 | 293 | 277 | 81 | 758 |
| Random Forest | 63,07% | 79,68% | 52,19% | 0,8426 | 298 | 273 | 76 | 762 |
| XGBoost | 62,29% | 79,95% | 51,02% | 0,8447 | 299 | 287 | 75 | 748 |

Random Forest corregido es el candidato elegido por CV, no por test. Su F1 de prueba baja de 63,76% a 63,07%, pero cumple el criterio docente y mejora su F1 CV. Detecta 13 abandonos más y genera 38 falsas alarmas más que su primera configuración. La elección no se fundamenta en una supuesta superioridad estadística.

| Costo FN/FP | Regresión Logística | Árbol de Decisión | Random Forest | XGBoost |
|---|---:|---:|---:|---:|
| 1 | 364 | 358 | 349 | 362 |
| 2 | 444 | 439 | 425 | 437 |
| 4 | 604 | 601 | 577 | 587 |
| 6 | 764 | 763 | 729 | 737 |
| 14 | 1404 | 1411 | 1337 | 1337 |
| 20 | 1884 | 1897 | 1793 | 1787 |

Entre los candidatos que cumplen la restricción, Random Forest minimiza el costo hipotético para 0 ≤ r < 14, y XGBoost para r > 14; empatan en r=14. El costo no representa beneficios reales. RF corregido: tasa FP de 23,71% (SeniorCitizen=0) y 45,97% (SeniorCitizen=1), brecha 22,26 pp. Debe investigarse el impacto por grupo antes de desplegar. La propuesta es un piloto controlado que mida retención incremental, costo por retenido y errores por grupo. El test ya fue conocido en evaluaciones previas; se necesitan datos futuros para validar el rendimiento de forma independiente.

![Costos de candidatos elegibles](images/costos_control.png)

## 13. Reproducibilidad y estructura
Ejecución completa de las 48 celdas de código, sin errores, en Python 3.13.5 con las versiones exactas de [requirements.txt](requirements.txt). Las cifras y gráficos corresponden a esta ejecución. La versión de XGBoost es 3.1.3; al cambiar versiones pueden cambiar los resultados. En la EP3 se documentó XGBoost 3.4.1; en esta ejecución se utiliza 3.1.3. El F1 de XGBoost en prueba pasó de 62,96% (EP3) a 62,49% (primera optimización del EFT) y a 62,29% tras el control adicional; se regeneraron las métricas, gráficos y costos, sin cambiar las grillas. Las grillas originales no fueron modificadas; se añadieron 24 configuraciones para controlar el sobreajuste.

```bash
python -m venv .venv
# Activar el entorno según el sistema operativo.
python -m pip install -r requirements.txt
python -m notebook
```
Abrir `notebooks/EFT_Machine_Learning.ipynb` y ejecutar todas las celdas en orden (Restart Kernel and Run All Cells). Las rutas del CSV funcionan desde la raíz o la carpeta notebooks. El archivo results.json reúne las tablas numéricas de esta ejecución; las imágenes provienen de sus salidas.

```text
EFT_Grupo8_Entrega/
├── README.md
├── requirements.txt
├── results.json
├── data/
│   └── Telco_Customer_Churn_Dataset.csv
├── notebooks/
│   └── EFT_Machine_Learning.ipynb
├── images/
└── presentation/
    └── EFT_Presentacion_Final.pptx
```

La presentación contiene 11 diapositivas. Las métricas de la primera búsqueda, el control de sobreajuste y la prueba final se presentan como etapas distintas. El informe y el notebook incluyen el detalle técnico complementario. El notebook contiene la evidencia detallada de los 12 indicadores. No se requiere ningún archivo externo para reproducir el análisis con el CSV incluido.
