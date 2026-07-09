# ============================================================
# House Price Prediction — Streamlit App
# ============================================================

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----- Configuración de la página -----
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Factor de conversión
M2_TO_SQFT = 10.764

# ----- Cargar modelo y features -----
@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model    = joblib.load(os.path.join(base_dir, "models", "xgboost_model.pkl"))
    features = joblib.load(os.path.join(base_dir, "models", "feature_names.pkl"))
    return model, features

model, feature_names = load_model()

# ----- Header -----
st.title("🏠 House Price Predictor")
st.markdown("Ingresa las características de una vivienda y obtén una estimación del precio de venta.")
st.divider()

# ----- Inputs del usuario -----
st.subheader("Características de la vivienda")

col1, col2 = st.columns(2)

with col1:
    overall_qual    = st.slider("Calidad general (1-10)", 1, 10, 5)
    gr_liv_area_m2  = st.number_input("Área habitable (m²)", 50, 560, 140)
    total_bsmt_m2   = st.number_input("Área del sótano (m²)", 0, 280, 74)
    first_flr_m2    = st.number_input("Área 1er piso (m²)", 28, 370, 93)
    second_flr_m2   = st.number_input("Área 2do piso (m²)", 0, 186, 0)
    year_built      = st.number_input("Año de construcción", 1870, 2010, 1990)
    year_remod      = st.number_input("Año de remodelación", 1950, 2010, 1990)

with col2:
    garage_cars     = st.selectbox("Capacidad del garaje (autos)", [0, 1, 2, 3, 4])
    garage_area_m2  = st.number_input("Área del garaje (m²)", 0, 140, 37)
    full_bath       = st.selectbox("Baños completos", [0, 1, 2, 3])
    half_bath       = st.selectbox("Medios baños", [0, 1, 2])
    tot_rms_abv_grd = st.selectbox("Habitaciones sobre nivel", [2, 3, 4, 5, 6, 7, 8, 9, 10])
    fireplaces      = st.selectbox("Chimeneas", [0, 1, 2, 3])
    yr_sold         = st.selectbox("Año de venta", [2006, 2007, 2008, 2009, 2010])

st.divider()

# ----- Predicción -----
if st.button(" Estimar precio", use_container_width=True, type="primary"):

   #Conversion a m**2
    gr_liv_area   = gr_liv_area_m2 * M2_TO_SQFT
    total_bsmt_sf = total_bsmt_m2  * M2_TO_SQFT
    first_flr_sf  = first_flr_m2   * M2_TO_SQFT
    second_flr_sf = second_flr_m2  * M2_TO_SQFT
    garage_area   = garage_area_m2 * M2_TO_SQFT

    # Construir las features
    house_age           = yr_sold - year_built
    years_since_remodel = yr_sold - year_remod
    total_sf            = total_bsmt_sf + first_flr_sf + second_flr_sf
    total_bathrooms     = full_bath + half_bath * 0.5
    total_porch_sf      = 0
    was_remodeled       = int(year_built != year_remod)

    # DataFrame vacío con todas las features del modelo
    input_df = pd.DataFrame(0, index=[0], columns=feature_names)

    numeric_inputs = {
        "OverallQual":       overall_qual,
        "GrLivArea":         gr_liv_area,
        "TotalBsmtSF":       total_bsmt_sf,
        "1stFlrSF":          first_flr_sf,
        "2ndFlrSF":          second_flr_sf,
        "YearBuilt":         year_built,
        "YearRemodAdd":      year_remod,
        "GarageCars":        garage_cars,
        "GarageArea":        garage_area,
        "FullBath":          full_bath,
        "HalfBath":          half_bath,
        "TotRmsAbvGrd":      tot_rms_abv_grd,
        "Fireplaces":        fireplaces,
        "YrSold":            yr_sold,
        "TotalSF":           total_sf,
        "TotalBathrooms":    total_bathrooms,
        "TotalPorchSF":      total_porch_sf,
        "HouseAge":          house_age,
        "YearsSinceRemodel": years_since_remodel,
        "WasRemodeled":      was_remodeled,
        "HasGarage":         int(garage_area > 0),
        "HasBasement":       int(total_bsmt_sf > 0),
        "HasFireplace":      int(fireplaces > 0),
        "HasPool":           0,
    }

    for col, val in numeric_inputs.items():
        if col in input_df.columns:
            input_df[col] = val

    # Predicción
    log_pred = model.predict(input_df)[0]
    price    = np.expm1(log_pred)

    # Mostrar resultado
    st.success(f"### Precio estimado: ${price:,.0f} USD")

    # Rango de confianza aproximado
    rmse = 10148
    low  = max(0, price - rmse)
    high = price + rmse
    st.info(f" Rango estimado: **${low:,.0f}** — **${high:,.0f}** USD")

    # Resumen de inputs
    st.divider()
    st.subheader(" Resumen de la vivienda")

    total_sf_m2 = total_bsmt_m2 + first_flr_m2 + second_flr_m2
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    summary_col1.metric("Área total", f"{total_sf_m2:,} m²")
    summary_col2.metric("Calidad general", f"{overall_qual}/10")
    summary_col3.metric("Antigüedad", f"{house_age} años")

# ----- Footer -----
st.divider()
st.caption("Proyecto de portafolio | Dataset: Ames Housing (Kaggle) | Modelo: Gradient Boosting")