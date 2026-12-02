# app.py
# Aplicación web en Streamlit para analizar el sentimiento de comentarios.
# El modelo se entrenó con reseñas de productos de comida pedidos en Amazon
# (Amazon Fine Food Reviews), por eso la app indica al usuario sobre qué
# tipo de comentario debe escribir y le muestra ejemplos.
# Si el comentario está en español, se traduce a inglés antes de pasarlo al modelo,
# porque el modelo se entrenó con reseñas en inglés.

import re
import unicodedata
import streamlit as st
import joblib
import pandas as pd
from deep_translator import GoogleTranslator, MyMemoryTranslator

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

    /* Cuadro de texto blanco con borde rosa */
    textarea {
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


# ---------- Diccionario básico español -> inglés (último recurso) ----------
# Se usa solo si los traductores en línea fallan. Las palabras van sin tildes.
DICCIONARIO = {
    # Estado y calidad del producto
    "llego": "arrived", "llegaron": "arrived", "perfecto": "perfect", "estado": "condition",
    "calidad": "quality", "producto": "product", "productos": "products",
    "vencido": "expired", "vencida": "expired", "vencidos": "expired",
    "agrio": "sour", "agria": "sour", "rancio": "stale", "rancias": "stale", "rancia": "stale",
    "fresco": "fresh", "fresca": "fresh", "frescos": "fresh", "frescas": "fresh",
    "crujiente": "crunchy", "crujientes": "crunchy", "blandas": "soft", "blanda": "soft",
    "derramada": "spilled", "derramado": "spilled", "aplastadas": "crushed",
    # Opiniones positivas
    "delicioso": "delicious", "deliciosa": "delicious", "deliciosos": "delicious",
    "riquisimo": "delicious", "riquisima": "delicious", "rico": "tasty", "rica": "tasty",
    "excelente": "excellent", "bueno": "good", "buena": "good", "bien": "good",
    "encanto": "loved", "encanta": "love", "encantaron": "loved", "recomiendo": "recommend",
    "recomendado": "recommended", "suave": "smooth", "mejor": "best",
    # Opiniones negativas
    "malo": "bad", "mala": "bad", "mal": "bad", "pesimo": "terrible", "pesima": "terrible",
    "horrible": "horrible", "fatal": "awful", "asqueroso": "disgusting",
    "decepcion": "disappointment", "decepcionante": "disappointing", "salieron": "were",
    "salio": "was", "peor": "worst",
    # Neutrales
    "normal": "average", "regular": "average", "cumple": "okay", "nada": "nothing",
    "especial": "special", "esperaba": "expected", "poco": "little", "mas": "more",
    # Productos
    "cafe": "coffee", "papas": "chips", "papa": "chip", "salsa": "sauce", "dulces": "candy",
    "galletas": "cookies", "sabor": "flavor", "aroma": "aroma", "olor": "smell",
    # Palabras de conexión
    "no": "not", "ni": "nor", "muy": "very", "mucho": "very much", "pero": "but",
    "y": "and", "es": "is", "esta": "is", "estaba": "was", "estan": "are",
    "sabia": "tasted", "sabe": "tastes", "comprar": "buy", "compraria": "buy",
    "volveria": "would", "vuelvo": "go back", "volver": "go back",
    "vale": "worth", "cuesta": "cost", "tiempo": "time",
}


def quitar_tildes(texto):
    # Quita tildes y diéresis: "café" -> "cafe"
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )


def traducir_con_diccionario(texto):
    # Traducción básica palabra por palabra; las palabras desconocidas se dejan igual
    palabras = re.findall(r"[a-z]+", quitar_tildes(texto.lower()))
    return " ".join(DICCIONARIO.get(p, p) for p in palabras)


# ---------- Traducción con respaldo ----------
def parece_sin_traducir(original, resultado):
    # Si el resultado es igual al original y tiene letras de español, no se tradujo
    igual = resultado.strip().lower() == original.strip().lower()
    return igual and any(c in original.lower() for c in "áéíóúñ¿¡")


def traducir_a_ingles(texto):
    """Traduce el texto a inglés.
    Devuelve (texto_traducido, metodo, lista_de_errores).
    Orden: Google Translate -> MyMemory -> diccionario interno."""
    errores = []

    # Intento 1: Google Translate (detecta el idioma solo)
    try:
        resultado = GoogleTranslator(source="auto", target="en").translate(texto)
        if resultado and resultado.strip() and not parece_sin_traducir(texto, resultado):
            return resultado, "google", errores
        errores.append("Google: devolvió el texto sin traducir")
    except Exception as e:
        errores.append(f"Google: {type(e).__name__}")

    # Intento 2: MyMemory (traductor gratuito de respaldo, origen español)
    try:
        resultado = MyMemoryTranslator(source="es-ES", target="en-GB").translate(texto)
        if resultado and resultado.strip() and not parece_sin_traducir(texto, resultado):
            return resultado, "mymemory", errores
        errores.append("MyMemory: devolvió el texto sin traducir")
    except Exception as e:
        errores.append(f"MyMemory: {type(e).__name__}")

    # Intento 3: diccionario interno (menos preciso, pero siempre disponible)
    return traducir_con_diccionario(texto), "diccionario", errores


modelo = cargar_modelo()

# ---------- Interfaz ----------
st.title("🌸 Analizador de Sentimientos (NLP) - UNAH -Vianey Diaz")

# Texto de contexto en negrita: explica sobre qué debe ser el comentario
st.markdown(
    "**Comentarios sobre productos de comida pedidos en la página de Amazon "
    "(café, papas, snacks, salsas, dulces, té, etc.). Escribe tu opinión sobre el "
    "producto: su sabor, su calidad o su estado al llegar.**"
)

st.write("El modelo dirá si tu comentario es positivo, negativo o neutral.")

# Ejemplos de comentarios para que el usuario sepa cómo escribirlos
with st.expander("💡 Ver ejemplos de comentarios"):
    st.markdown(
        """
        **Positivos**
        - El café salió excelente, con muy buen sabor y aroma.
        - Las papas llegaron frescas y crujientes, las recomiendo.
        - La salsa está deliciosa y el producto llegó en perfecto estado.

        **Negativos**
        - El café estaba vencido y sabía horrible.
        - Las papas llegaron aplastadas y de mala calidad.
        - La salsa llegó derramada y no la volvería a comprar.

        **Neutrales**
        - El café está normal, ni bueno ni malo.
        - Las papas están bien, nada especial.
        - La salsa es regular, esperaba un poco más.
        """
    )

# Cuadro de texto donde el usuario escribe el comentario
texto = st.text_area(
    "Escribe tu comentario sobre el producto:",
    height=150,
    placeholder="Ejemplo: El café salió excelente, muy buen sabor",
)

# Casilla para activar o desactivar la traducción
usar_traduccion = st.checkbox(
    "Traducir al inglés antes de analizar (recomendado para español)", value=True
)

# Botón para ejecutar el análisis
if st.button("Analizar Sentimiento"):
    # Validamos que el usuario escribió algo
    if not texto.strip():
        st.warning("Por favor escribe un comentario primero.")
    else:
        # 1) Traducimos si la casilla está activada
        if usar_traduccion:
            texto_modelo, metodo, errores = traducir_a_ingles(texto)
        else:
            texto_modelo, metodo, errores = texto, "ninguno", []

        # Si se usó el diccionario interno, avisamos que es menos preciso
        if metodo == "diccionario":
            st.warning(
                "Los traductores en línea no respondieron, así que se usó un traductor "
                "básico interno. El resultado puede ser menos preciso."
            )
            with st.expander("Detalle técnico"):
                for e in errores:
                    st.write(f"- {e}")

        # 2) Limpiamos el texto igual que en el entrenamiento
        texto_limpio = limpiar_texto(texto_modelo)

        # 3) Predicción de la categoría y probabilidades de cada clase
        prediccion = modelo.predict([texto_limpio])[0]
        probabilidades = modelo.predict_proba([texto_limpio])[0]
        confianza = max(probabilidades) * 100

        # 4) Resultado con color según la categoría
        st.subheader("Resultado")
        if prediccion == "Positivo":
            st.success(f"😀 El comentario es: {prediccion}")
        elif prediccion == "Negativo":
            st.error(f"😞 El comentario es: {prediccion}")
        else:
            st.info(f"😐 El comentario es: {prediccion}")

        st.write(f"**Confianza del modelo:** {confianza:.1f}%")

        # Si la confianza es baja, lo indicamos
        if confianza < 50:
            st.caption("El modelo tiene poca seguridad con este comentario.")

        # Mostramos qué texto recibió realmente el modelo
        if usar_traduccion:
            st.caption(f"Texto enviado al modelo: {texto_modelo}")

        # Gráfico de probabilidades por clase
        datos = pd.DataFrame({"Probabilidad (%)": probabilidades * 100}, index=modelo.classes_)
        st.bar_chart(datos)

# ---------- Pie de página con el nombre de la estudiante ----------
st.markdown("---")
st.caption("Desarrollado por Vianey Amirany Diaz Morales")
