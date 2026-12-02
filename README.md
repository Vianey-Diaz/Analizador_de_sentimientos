# Analizador de Sentimientos (NLP)

**Estudiante:** Vianey Amirany Diaz Morales
**Asignatura:** Inteligencia Artificial / Computación en la Nube — Ing. Asalia Zavala

## Descripción
Servicio web que analiza un comentario sobre productos de comida pedidos en Amazon y lo clasifica
como **Positivo**, **Negativo** o **Neutral**, mostrando el porcentaje de confianza del modelo.
Si el comentario está en español, la app lo traduce a inglés antes de analizarlo, porque el modelo
se entrenó con reseñas en inglés.

## Enlaces
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
- **Notebook en Google Colab:** https://colab.research.google.com/drive/1vEttbJFSvzBUXGHXrUM1GnwL72HLpee8?usp=sharing
- **Aplicación en Streamlit:** https://sentimientoscoment-azkmo8x7ozk4jc9vhzdibey-vianeydiaz.streamlit.app/
- **Repositorio en GitHub:** https://github.com/Vianey-Diaz/Analizador_de_sentimientos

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

La clase **Neutral** es la más difícil de clasificar (f1 de 0.62), porque los comentarios de 3 estrellas
mezclan palabras positivas y negativas. Las clases Positivo y Negativo se clasifican mejor.

## Evidencia de pruebas

**Métricas de evaluación en Colab**

![Métricas en Colab](Colab_captura.png)

**Matriz de confusión**

![Matriz de confusión](Matriz_confusion.png)

**Clasificador funcionando en Streamlit**

![App en Streamlit](Streamlit_captura.png)

## Estructura del repositorio
```
Analizador_de_sentimientos/
├── app.py                                       # Aplicación web en Streamlit
├── requirements.txt                             # Librerías necesarias
├── modelo_sentimientos.joblib                   # Modelo exportado desde Google Colab
├── Analizador_de_sentimientos_Vianey_Diaz.ipynb # Notebook ejecutado en Google Colab
├── dataset_muestra_15000.csv                    # Muestra usada para entrenar
├── Matriz_confusion.png                         # Matriz de confusión
├── Colab_captura.png                            # Evidencia: métricas en Colab
├── Streamlit_captura.png                        # Evidencia: app en Streamlit
└── README.md
```

## Ejecutar en local
```
pip install -r requirements.txt
streamlit run app.py
```
