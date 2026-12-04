# Triaje inteligente de solicitudes hipotecarias

Aplicación del Trabajo de Fin de Máster *Triaje inteligente y auditable de solicitudes hipotecarias con datos públicos HMDA* (Máster en Big Data, Data Science e Inteligencia Artificial, UCM).

La aplicación estima la **probabilidad de denegación** de una solicitud hipotecaria, recomienda su **carril de tramitación** (vía rápida o revisión estándar) y **explica** qué factores han pesado en cada caso. El modelo no deniega: solo decide qué expedientes pueden tramitarse con revisión simplificada.

## Contenido

| Fichero | Función |
|---|---|
| `app.py` | Interfaz Streamlit: solicitud individual, lote CSV e información del modelo |
| `motor.py` | Predicción, política de umbral por finalidad y explicación SHAP (sin interfaz) |
| `tfm_utils.py` | Transformaciones compartidas con el entrenamiento (mismo código que los notebooks) |
| `modelos/modelo_app.joblib` | *Pipeline* completo: preprocesado + XGBoost |
| `modelos/configuracion_app.json` | Variables, umbrales y métricas de evaluación en 2025 |
| `datos/ejemplos_app.csv` | 20 solicitudes reales de 2025 para probar el modo lote |
| `requirements.txt` | Versiones exactas de las librerías usadas en el entrenamiento |

## Ejecución en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

La aplicación se abre en `http://localhost:8501`. Necesita poca memoria: solo carga el modelo, no los datos de entrenamiento.

## Publicación en Streamlit Community Cloud

1. Sube el contenido de esta carpeta a un repositorio de GitHub (público o privado).
2. En [share.streamlit.io](https://share.streamlit.io), elige **Create app → Deploy a public app from GitHub**.
3. Indica el repositorio, la rama y el fichero principal `app.py`.
4. En **Advanced settings**, elige la misma versión de Python que figura al principio de `requirements.txt`.
5. Pulsa **Deploy**. En unos minutos tendrás un enlace público para compartir.

## Formato del modo lote

Un CSV con una solicitud por fila y columnas con los nombres de HMDA. Las columnas que falten se tratan como dato ausente.

| Columna | Contenido |
|---|---|
| `loan_purpose` | 1 compra, 31 refinanciación, 32 refinanciación con disposición (**obligatoria**) |
| `loan_type` | 1 convencional, 2 FHA, 3 VA, 4 RHS/FSA |
| `loan_amount`, `property_value` | En dólares |
| `income` | Ingresos anuales en **miles** de dólares (como en HMDA) |
| `dti_tramo` | Tramo de DTI con el formato de HMDA (`<20%`, `20%-<30%`, `36`…, `>60%`, `NA`) |
| `combined_loan_to_value_ratio` | LTV combinada en % |
| `aus_1`, `applicant_credit_score_type`, `co_applicant_credit_score_type`, `submission_of_application` | Códigos HMDA |
| `state_code`, `county_code`, `lei` | Estado, condado (FIPS) y entidad (LEI) |
| `denegada` | Opcional: resultado real (1/0), para comparar |

## Límites

El modelo no ve la puntuación de crédito ni la información que aflora durante la tramitación; se entrenó con tres estados (Arizona, Georgia y Ohio) y sus umbrales deben recalibrarse periódicamente. El acceso a la vía rápida difiere entre grupos demográficos, por lo que su uso requiere auditorías de equidad periódicas y revisión humana de todo lo que no va por la vía rápida.
