# Analizador de Sentimientos (NLP)

**Estudiante:** Vianey Amirany Diaz Morales
**Asignatura:** Inteligencia Artificial / Computación en la Nube — Ing. Asalia Zavala

## Descripción
Servicio web que analiza una reseña escrita por el usuario y la clasifica como **Positivo**, **Negativo** o **Neutral**,
mostrando el porcentaje de confianza del modelo. Si la reseña está en español, la app la traduce a inglés antes de
analizarla, porque el modelo se entrenó con reseñas en inglés.

## Enlaces
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
- **Notebook en Google Colab:** PEGA_AQUI_EL_ENLACE_DE_TU_COLAB
- **Aplicación en Streamlit:** PEGA_AQUI_EL_ENLACE_DE_TU_APP_STREAMLIT

## Modelo
- Datos: Amazon Fine Food Reviews. 1-2 estrellas = Negativo, 3 = Neutral, 4-5 = Positivo.
- Muestra balanceada de 15,000 reseñas (5,000 por clase), 80% entrenamiento y 20% prueba.
- Pipeline de Scikit-Learn: `TfidfVectorizer` + `LogisticRegression`, guardado en `modelo_sentimientos.joblib`.
- **Exactitud (accuracy) en prueba: 70.57%**

```
              precision    recall  f1-score   support

    Negativo       0.70      0.72      0.71      1000
     Neutral       0.62      0.62      0.62      1000
    Positivo       0.79      0.78      0.79      1000

    accuracy                           0.71      3000
   macro avg       0.71      0.71      0.71      3000
weighted avg       0.71      0.71      0.71      3000

```

## Evidencia de pruebas
**Métricas de evaluación en Colab**

![Metricas en Colab](captura_colab.png)

**Matriz de confusión**

![Matriz de confusion](matriz_confusion.png)

**Clasificador funcionando en Streamlit**

![App en Streamlit](captura_streamlit.png)

## Estructura del repositorio
```
analizador-sentimientos/
├── app.py                        # Aplicación web en Streamlit
├── requirements.txt              # Librerías necesarias
├── modelo_sentimientos.joblib    # Modelo exportado desde Google Colab
├── entrenamiento.ipynb           # Notebook ejecutado en Google Colab
├── dataset_muestra_15000.csv     # Muestra usada para entrenar
├── matriz_confusion.png
├── .streamlit/config.toml        # Tema rosa pastel
└── README.md
```

## Ejecutar en local
```
pip install -r requirements.txt
streamlit run app.py
```
