"""Streamlit | Estimación del puntaje de taza de café arábica."""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


MODELO = Path(__file__).resolve().with_name("modelo_cafe_votacion.joblib")
CATEGORICAS = ("pais", "variedad", "beneficio", "color")
NUMERICAS = (
    "altitud_m", "humedad_fraccion", "defectos_primarios",
    "defectos_secundarios", "peso_lote_kg",
)
VARIABLES = CATEGORICAS + NUMERICAS

ESTILO = """
<style>
.stApp { background: #f8f4eb; color: #26332a; }
[data-testid="stHeader"] { background: #f8f4eb; }
[data-testid="stMainBlockContainer"] {
    max-width: 1110px; padding-top: 3.3rem; padding-bottom: 2.5rem;
}
.cafe-portada {
    background: linear-gradient(90deg,#1d382d 19%,#264635e8 46%,#26463555 100%),
        url("https://images.pexels.com/photos/19455179/pexels-photo-19455179.jpeg?auto=compress&cs=tinysrgb&w=1100")
        center 46% / cover;
    background-color: #264635; border-radius: 19px; color: #fff8e9;
    padding: clamp(1.55rem, 5vw, 3.15rem); margin-bottom: 1.65rem;
}
.cafe-portada small {
    color: #f1cba6; font-size: .74rem; font-weight: 700; letter-spacing: .17em;
}
.cafe-portada h1 {
    color: #fff8e9; font-family: Georgia, serif;
    font-size: clamp(2.2rem, 5vw, 3.6rem); font-weight: 500;
    line-height: 1.07; margin: .45rem 0; padding: 0;
}
.cafe-portada p { color: #fff3df; margin: .8rem 0 0; max-width: 33rem; }
.cafe-resultado {
    background: #e8eee3; border: 1px solid #cedbca; color: #26332a;
    border-radius: 15px; padding: 1.25rem 1.35rem; min-height: 11rem;
}
.cafe-resultado h2 {
    color: #284232; font-family: Georgia, serif;
    font-size: 1.45rem; margin: 0 0 .45rem; padding: 0;
}
.cafe-resultado p { color: #384e3f; margin: .35rem 0 0; }
.cafe-puntos {
    color: #234433; font-family: Georgia, serif;
    font-size: 3.4rem; line-height: 1.18;
}
.cafe-puntos small { font: 500 1.02rem sans-serif; }
[data-testid="stForm"] { background: #fffcf5; border: 1px solid #e3dac9; }
[data-testid="stForm"] [data-testid="stWidgetLabel"] p { color: #26332a; }
[data-testid="stForm"] .react-aria-ComboBox > div:has(> input[role="combobox"]),
[data-testid="stForm"] [data-testid="stNumberInputContainer"] {
    color-scheme: light; background: #fffaf1; color: #26332a; border-color: #a89c89;
}
[data-testid="stForm"] .react-aria-ComboBox > div:has(> input[role="combobox"]):focus-within,
[data-testid="stForm"] [data-testid="stNumberInputContainer"]:focus-within {
    outline: 2px solid #3e604b; outline-offset: 1px;
}
[data-testid="stForm"] input { color: #26332a; caret-color: #26332a; }
[data-testid="stForm"] input::placeholder { color: #5e695f; opacity: 1; }
[data-testid="stForm"] .react-aria-ComboBox button,
[data-testid="stForm"] [data-testid="stNumberInputContainer"] button {
    background: transparent; color: #3e604b;
}
[data-testid="stForm"] .react-aria-ComboBox button:hover,
[data-testid="stForm"] [data-testid="stNumberInputContainer"] button:enabled:hover {
    background: #e8eee3;
}
[data-testid="stForm"] [data-testid="stNumberInputContainer"] button:disabled {
    color: #70796f;
}
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {
    background: #fffaf1; color: #26332a;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:is(:hover, [data-focused]) {
    background: #e8eee3;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {
    background: #dce9da; font-weight: 600;
}
[data-testid="stFormSubmitButton"] button {
    background: #9a4a35; border-color: #9a4a35; color: #fff8e9;
}
[data-testid="stFormSubmitButton"] button:hover {
    background: #753523; border-color: #753523; color: #fff8e9;
}
.cafe-credito { color: #5b6257; font-size: .76rem; margin-top: .4rem; }
.cafe-credito a { color: #3e604b; }
</style>
"""

PORTADA = """
<header class="cafe-portada">
    <small>CAFÉ ARÁBICA</small>
    <h1>Calidad en taza</h1>
    <p>Estima el puntaje de taza a partir de las características del lote.</p>
</header>
"""


def cargar_modelo(ruta, version_archivo=None):
    """Carga el ensamble y obtiene las categorías aprendidas."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        modelo = joblib.load(ruta)

    if tuple(modelo.feature_names_in_) != VARIABLES:
        raise ValueError("El archivo no tiene las nueve variables del proyecto.")

    categorias = {}
    for estimador in modelo.estimators_:
        preprocesamiento = estimador.named_steps["preprocesamiento"]
        codificador = preprocesamiento.named_transformers_["categoricas"].named_steps["onehot"]
        columnas = next(
            campos for nombre, _, campos in preprocesamiento.transformers_
            if nombre == "categoricas"
        )
        opciones = {
            campo: tuple(str(valor) for valor in valores if pd.notna(valor))
            for campo, valores in zip(columnas, codificador.categories_, strict=True)
        }
        if categorias and opciones != categorias:
            raise ValueError("Los codificadores del ensamble tienen categorías distintas.")
        categorias = opciones
    if set(categorias) != set(CATEGORICAS):
        raise ValueError("El archivo no contiene las categorías esperadas.")

    return modelo, categorias


def preparar_lote(valores):
    """Construye una fila con los nombres y tipos usados al entrenar."""
    if all(valores[campo] is None for campo in VARIABLES):
        raise ValueError("Ingresa al menos un dato del lote.")
    if valores["humedad_fraccion"] is not None and not 0 < valores["humedad_fraccion"] < 1:
        raise ValueError("La humedad debe ser mayor que 0 % y menor que 100 %.")
    if valores["peso_lote_kg"] is not None and valores["peso_lote_kg"] <= 0:
        raise ValueError("El peso total del lote debe ser mayor que 0 kg.")

    fila = pd.DataFrame(
        [{campo: np.nan if valores[campo] is None else valores[campo] for campo in VARIABLES}],
        columns=VARIABLES,
    )
    return fila.astype({campo: float if campo in NUMERICAS else object for campo in VARIABLES})


def predecir_lote(modelo, valores):
    puntaje = float(modelo.predict(preparar_lote(valores))[0])
    if not np.isfinite(puntaje):
        raise ValueError("El modelo no devolvió un puntaje válido.")
    return puntaje


def main():
    import streamlit as st

    st.set_page_config(page_title="Calidad en taza · Café arábica", page_icon="☕", layout="wide")
    st.markdown(ESTILO + PORTADA, unsafe_allow_html=True)

    if not MODELO.is_file():
        st.error("Ubica el archivo modelo_cafe_votacion.joblib en la misma carpeta que app.py.")
        st.stop()

    try:
        modelo, categorias = st.cache_resource(show_spinner=False)(cargar_modelo)(
            MODELO, MODELO.stat().st_mtime_ns
        )
    except InconsistentVersionWarning as error:
        st.error(f"El modelo fue guardado con scikit-learn {error.original_sklearn_version}.")
        st.stop()
    except (OSError, AttributeError, ImportError, KeyError, ValueError, TypeError):
        st.error("No se pudo cargar el ensamble del proyecto. Revisa el archivo y sus dependencias.")
        st.stop()

    entrada, salida = st.columns([1.8, 1], gap="large")
    with entrada:
        with st.form("datos_lote", border=True, enter_to_submit=False):
            st.subheader("Datos del lote")
            st.caption("Escribe los valores numéricos directamente. Deja en blanco los datos que desconozcas.")
            origen, proceso = st.columns(2)
            with origen:
                pais = st.selectbox("País de origen", categorias["pais"], index=None, placeholder="Seleccionar")
                variedad = st.selectbox("Variedad", categorias["variedad"], index=None, placeholder="Seleccionar")
            with proceso:
                beneficio = st.selectbox("Método de beneficio", categorias["beneficio"], index=None, placeholder="Seleccionar")
                color = st.selectbox("Color del grano", categorias["color"], index=None, placeholder="Seleccionar")
            medidas, defectos = st.columns(2)
            indicacion = "Escribir valor"
            with medidas:
                altitud = st.number_input(
                    "Altitud (m s. n. m.)", 0.0, 2500.0, value=None, step=1.0, placeholder=indicacion,
                )
                humedad = st.number_input(
                    "Humedad (%)", 0.0, 100.0, value=None, step=0.1, placeholder=indicacion,
                )
                peso = st.number_input(
                    "Peso total del lote (kg)", 0.0, value=None, step=1.0, placeholder=indicacion,
                )
            with defectos:
                primarios = st.number_input(
                    "Defectos primarios", min_value=0, value=None, step=1, placeholder=indicacion,
                )
                secundarios = st.number_input(
                    "Defectos secundarios", min_value=0, value=None, step=1, placeholder=indicacion,
                )
            calcular = st.form_submit_button("Estimar puntaje de taza")

    with salida:
        puntaje = None
        if calcular:
            valores = {
                "pais": pais,
                "variedad": variedad,
                "beneficio": beneficio,
                "color": color,
                "altitud_m": altitud,
                "humedad_fraccion": humedad / 100 if humedad is not None else None,
                "defectos_primarios": primarios,
                "defectos_secundarios": secundarios,
                "peso_lote_kg": peso,
            }
            try:
                puntaje = predecir_lote(modelo, valores)
            except ValueError as error:
                st.warning(str(error))

        if puntaje is None:
            resultado = "<p>Completa los datos disponibles y selecciona Estimar puntaje de taza.</p>"
        else:
            puntos = f"{puntaje:.2f}".replace(".", ",")
            resultado = f'<div class="cafe-puntos">{puntos} <small>/ 100 puntos</small></div>'
        st.markdown(
            f'<section class="cafe-resultado" aria-live="polite"><h2>Puntaje estimado</h2>{resultado}</section>',
            unsafe_allow_html=True,
        )
        with st.expander("Desempeño en prueba"):
            st.write("RMSE de 2,30 puntos y MAE de 1,52 puntos en 393 registros.")
            st.caption("Ensamble de votación por promedio simple.")
        st.markdown(
            '<p class="cafe-credito">Fotografía de '
            '<a href="https://www.pexels.com/photo/close-up-of-a-branch-of-coffee-plant-with-beans-19455179/">'
            'Julian Cabrera S en Pexels</a></p>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
