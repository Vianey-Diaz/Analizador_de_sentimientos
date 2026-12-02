# app.py
# Aplicación web en Streamlit para analizar el sentimiento de comentarios.
# El usuario indica a qué se dedica la empresa, escribe un comentario y la app
# dice si es Positivo, Negativo o Neutral.
# Si el comentario está en español, se traduce a inglés antes de pasarlo al modelo,
# porque el modelo se entrenó con reseñas en inglés.

import re
import streamlit as st
import joblib
import pandas as pd
from deep_translator import GoogleTranslator

# ---------- Configuración de la página ----------
st.set_page_config(page_title="Analizador de Sentimientos", page_icon="🌸")

# ---------- Estilo: fondo rosa pastel ----------
st.markdown(
    """
    <style>
    /* Fondo rosa pastel de toda la aplicación */
    .stApp { background-color: #FFD6E8; }

    /* Barra superior transparente para que se vea el fondo */
    [data-testid="stHeader"] { background-color: transparent; }

    /* Color de títulos y textos (café rosado oscuro para que se lea bien) */
    h1, h2, h3, label, .stMarkdown p { color: #4A2C3A; }

    /* Cuadros de texto blancos con borde rosa */
    textarea, input[type="text"] {
        background-color: #FFFFFF !important;
        color: #4A2C3A !important;
        border: 2px solid #FF8FB1 !important;
        border-radius: 12px !important;
    }

    /* Botón rosa fuerte con letras blancas */
    .stButton > button {
        background-color: #FF8FB1;
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    .stButton > button p { color: #FFFFFF; }
    .stButton > button:hover { background-color: #E75480; color: #FFFFFF; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Limpieza de texto (la misma que se usó al entrenar en Colab) ----------
def limpiar_texto(texto):
    texto = str(texto).lower()                         # a minúsculas
    texto = re.sub(r"<[^>]+>", " ", texto)             # quita etiquetas HTML
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)    # quita enlaces
    texto = re.sub(r"[^a-z\s]", " ", texto)            # quita signos y caracteres especiales
    texto = re.sub(r"\s+", " ", texto).strip()         # quita espacios de más
    return texto


# ---------- Carga del modelo (se hace una sola vez) ----------
@st.cache_resource
def cargar_modelo():
    # Carga el pipeline completo (TF-IDF + Regresión Logística)
    return joblib.load("modelo_sentimientos.joblib")


# ---------- Traducción ----------
def traducir_a_ingles(texto):
    """Traduce el texto a inglés. Si falla, devuelve el texto original."""
    try:
        # source="auto" detecta el idioma solo; target="en" = inglés
        return GoogleTranslator(source="auto", target="en").translate(texto)
    except Exception:
        # Sin conexión o servicio caído: seguimos con el texto original
        return texto


modelo = cargar_modelo()

# ---------- Interfaz ----------
st.title("🌸 Analizador de Sentimientos")
st.write(
    "Cuéntame a qué se dedica la empresa, escribe un comentario sobre ella "
    "y el modelo dirá si es positivo, negativo o neutral."
)

# --- Paso 1: contexto de la empresa ---
st.subheader("1. Contexto de la empresa")
empresa = st.text_input("Nombre de la empresa:", placeholder="Ejemplo: Dulce Rincón")
actividad = st.text_area(
    "¿A qué se dedica o qué vende?",
    height=100,
    placeholder="Ejemplo: Es una pastelería que vende pasteles, galletas y café.",
)

# --- Paso 2: comentario a analizar ---
st.subheader("2. Comentario")
texto = st.text_area(
    "Escribe tu opinión sobre la empresa:",
    height=130,
    placeholder="Ejemplo: Los pasteles son deliciosos y la atención fue excelente",
)

# Casilla para activar o desactivar la traducción
usar_traduccion = st.checkbox(
    "Traducir al inglés antes de analizar (recomendado para español)", value=True
)

# Botón para ejecutar el análisis
if st.button("Analizar Sentimiento"):
    # Validamos que el usuario llenó los tres campos
    if not empresa.strip() or not actividad.strip() or not texto.strip():
        st.warning("Por favor completa el nombre de la empresa, a qué se dedica y el comentario.")
    else:
        # 1) Traducimos si la casilla está activada
        texto_modelo = traducir_a_ingles(texto) if usar_traduccion else texto

        # 2) Limpiamos el texto igual que en el entrenamiento
        texto_limpio = limpiar_texto(texto_modelo)

        # 3) Predicción de la categoría y probabilidades de cada clase
        prediccion = modelo.predict([texto_limpio])[0]
        probabilidades = modelo.predict_proba([texto_limpio])[0]
        confianza = max(probabilidades) * 100

        # 4) Resumen del contexto y del comentario analizado
        st.subheader("Resultado")
        st.markdown(f"**Empresa:** {empresa}")
        st.markdown(f"**Actividad:** {actividad}")
        st.markdown(f"**Comentario:** {texto}")

        # 5) Resultado con color según la categoría
        if prediccion == "Positivo":
            st.success(f"😀 El comentario sobre {empresa} es: {prediccion}")
        elif prediccion == "Negativo":
            st.error(f"😞 El comentario sobre {empresa} es: {prediccion}")
        else:
            st.info(f"😐 El comentario sobre {empresa} es: {prediccion}")

        st.write(f"**Confianza del modelo:** {confianza:.1f}%")

        # Mostramos qué texto recibió realmente el modelo
        if usar_traduccion:
            st.caption(f"Texto enviado al modelo: {texto_modelo}")

        # Gráfico de probabilidades por clase
        datos = pd.DataFrame({"Probabilidad (%)": probabilidades * 100}, index=modelo.classes_)
        st.bar_chart(datos)
