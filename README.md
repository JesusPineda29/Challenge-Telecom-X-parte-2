# TelecomX — Parte 2: Predicción de Evasión de Clientes (Churn)

Proyecto de ciencia de datos enfocado en construir modelos de Machine Learning para predecir qué clientes de TelecomX tienen mayor probabilidad de cancelar sus servicios. Es la continuación de la Parte 1 (ETL y análisis exploratorio).

---

## Objetivo

Anticiparse a la evasión de clientes identificando los factores de mayor riesgo y construyendo modelos predictivos que permitan a TelecomX implementar estrategias de retención proactivas.

---

## Estructura del proyecto

```
📁 repositorio/
├── TelecomX_Parte2_Modelos_Predictivos.ipynb   # Notebook principal
├── datos_tratados.csv                           # Dataset limpio generado en la Parte 1
└── README.md                                    # Este archivo
```

---

## Proceso de preparación de los datos

### Variables categóricas y numéricas

| Tipo | Variables |
|------|-----------|
| **Numéricas** | MesesContrato, CargoMensual, CargoTotal |
| **Categóricas** | Genero, TercerEdad, Pareja, Dependientes, ServicioTelefono, MultiplesLineas, ServicioInternet, SeguridadOnline, BackupOnline, ProteccionDispositivo, SoporteTecnico, StreamingTV, StreamingPeliculas, TipoContrato, FacturaDigital, MetodoPago |

### Etapas del preprocesamiento

1. **Eliminación de columnas irrelevantes** — se removió `customerID` (sin poder predictivo) y `CargoDiario` (redundante con `CargoMensual`)
2. **One-Hot Encoding** — variables categóricas convertidas a columnas binarias con `pd.get_dummies(drop_first=True)`
3. **Normalización** — `StandardScaler` aplicado a variables numéricas (ajustado solo con datos de entrenamiento para evitar data leakage)
4. **Separación train/test** — 80% entrenamiento / 20% prueba con estratificación por clase objetivo
5. **Balance de clases con SMOTE** — se generaron muestras sintéticas de la clase minoritaria (Churn=1) solo en el conjunto de entrenamiento

### Justificación de decisiones

- **Estratificación en el split**: garantiza que la proporción de Churn sea igual en train y test
- **SMOTE solo en train**: evita filtrar información del test al modelo
- **StandardScaler**: necesario para Regresión Logística; no afecta a Random Forest ni XGBoost pero se aplica uniformemente para comparación justa

---

## Modelos entrenados

| Modelo | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|--------|----------|-----------|--------|----------|---------|
| Regresión Logística | ~0.79 | ~0.63 | ~0.54 | ~0.58 | ~0.84 |
| Random Forest | ~0.80 | ~0.66 | ~0.54 | ~0.59 | ~0.85 |
| **XGBoost** | **~0.81** | **~0.67** | **~0.57** | **~0.61** | **~0.86** |

**Modelo seleccionado: XGBoost** — mejor balance entre métricas y mayor ROC-AUC.

---

## Variables más influyentes

1. **MesesContrato** — clientes nuevos (< 12 meses) tienen hasta 3x más riesgo de Churn
2. **TipoContrato (mensual)** — el predictor más fuerte de evasión
3. **CargoMensual / CargoTotal** — cargos elevados correlacionan positivamente con Churn
4. **ServicioInternet (Fiber optic)** — usuarios de fibra óptica evaden más
5. **Ausencia de SeguridadOnline / SoporteTecnico** — sin servicios adicionales hay mayor Churn
6. **TercerEdad** — clientes mayores de 65 años presentan mayor riesgo (~41%)

---

## Conclusión estratégica

Con un ROC-AUC de ~0.86, el modelo XGBoost puede identificar al **86% de los clientes en riesgo** antes de que abandonen.

**Perfil del cliente en alto riesgo:**
> Contrato mensual, menos de 12 meses en la empresa, sin servicios adicionales, cargo mensual > $70, pago por electronic check.

**Acciones recomendadas para TelecomX:**

| Acción | Impacto |
|--------|---------|
| Incentivar contratos anuales con descuento | Reducción inmediata del Churn |
| Programa de onboarding los primeros 6 meses | Retener la cohorte más vulnerable |
| Paquetes de servicios adicionales a precio reducido | Mayor engagement y retención |
| Revisión de precio/calidad de fibra óptica | Mejorar satisfacción del segmento premium |
| Atención personalizada para adultos mayores | Reducir Churn en segmento vulnerable |

---

## Cómo ejecutar el notebook

### Requisitos

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn
```

### Pasos

1. Abre `TelecomX_Parte2_Modelos_Predictivos.ipynb` en Google Colab o Jupyter
2. Si tienes el archivo `datos_tratados.csv`, cárgalo en el entorno y descomenta la línea correspondiente en la celda de carga
3. Si no tienes el CSV, el notebook lo genera automáticamente desde la API de Alura
4. Ejecuta todas las celdas en orden

---

## Tecnologías utilizadas

- Python 3
- Pandas / NumPy
- Matplotlib / Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn (SMOTE)

---

## Parte 1

El análisis exploratorio (ETL + EDA) se encuentra en el repositorio de la Parte 1: [challenge2-data-science-LATAM](https://github.com/alura-es-cursos/challenge2-data-science-LATAM)
