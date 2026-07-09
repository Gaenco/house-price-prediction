# 🏠 House Price Prediction

Modelo de Machine Learning para predecir el precio de venta de viviendas, entrenado con el dataset **Ames Housing** de Kaggle (1,460 propiedades, 79 variables).

## 🚀 Demo en vivo

👉 **[Abrir aplicación](https://house-price-prediction-dxoba3b2vtavgtgcbx9age.streamlit.app/)**

![App Preview](assets/app_preview.png)

---

## 📊 Resultados del modelo

| Métrica | Valor |
|--------|-------|
| Modelo final | Gradient Boosting |
| RMSE | ~$10,148 USD |
| MAE | ~$7,219 USD |
| R² | 0.98 |

> El modelo predice precios con un error promedio de **~$10k** sobre viviendas que pueden valer entre $100k y $500k.

---

##  ¿Qué hace este proyecto?

1. **EDA completo** — Análisis de distribuciones, correlaciones, valores nulos y outliers
2. **Feature Engineering** — 7 nuevas variables creadas, encoding ordinal y one-hot, imputación inteligente por vecindario
3. **Comparación de 5 modelos** — Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost con validación cruzada (5-fold)
4. **App interactiva** — Deploy en Streamlit Cloud donde puedes ingresar características y obtener una estimación en tiempo real

---

## 🗂️ Estructura del proyecto
```
house-price-prediction/
├── data/
│   ├── raw/               # Dataset original de Kaggle
│   └── processed/         # Datos procesados y submission
├── notebooks/
│   ├── 01_eda.ipynb               # Análisis exploratorio
│   ├── 02_feature_engineering.ipynb  # Limpieza y nuevas variables
│   └── 03_modeling.ipynb          # Entrenamiento y evaluación
├── app/
│   └── streamlit_app.py   # Aplicación web interactiva
├── models/
│   └── xgboost_model.pkl  # Modelo entrenado
├── requirements.txt
└── README.md
```

## 🛠️ Stack tecnológico

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.59-ff4b4b?logo=streamlit)
![Pandas](https://img.shields.io/badge/Pandas-3.0-purple?logo=pandas)

---

## ⚙️ Correr localmente

```bash
# 1. Clonar el repositorio
git clone https://github.com/Gaenco/house-price-prediction.git
cd house-price-prediction

# 2. Crear entorno virtual e instalar dependencias
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux
pip install -r requirements.txt

# 3. Correr la app
cd app
streamlit run streamlit_app.py
```

---

## 📈 Variables más importantes

Las 5 variables con mayor impacto en el precio según el modelo:

1. `OverallQual` — Calidad general de la vivienda (1-10)
2. `TotalSF` — Área total construida
3. `GrLivArea` — Área habitable sobre el suelo
4. `YearBuilt` — Año de construcción
5. `GarageCars` — Capacidad del garaje

---

## 📁 Dataset

[Ames Housing Dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) — Kaggle Competition  
1,460 viviendas · 79 variables · Ames, Iowa (2006-2010)