from fastapi import FastAPI
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

app = FastAPI(title="API de Predicción Multi-step")

# 1️⃣ Cargar datos una sola vez al iniciar la API
url = "https://docs.google.com/spreadsheets/d/1F9sjPIyhKxN1SolgKfrOsYlBlwUYymJ7hHdhFojCYnE/export?format=csv"
df = pd.read_csv(url)
df['Fecha'] = pd.to_datetime(df['Fecha'], dayfirst=True)
df = df.sort_values('Fecha')

# Columnas numéricas disponibles
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

# Configuración de multi-step
N_LAGS = 7
N_FORECAST = 7

@app.get("/predict/")
def predict(column: str):
    """
    Endpoint para predecir los próximos 7 días de la columna solicitada.
    Ejemplo de uso: /predict/?column=PM2.5
    """
    if column not in numeric_cols:
        return {"error": f"Columna inválida. Columnas disponibles: {numeric_cols}"}

    # 2️⃣ Preparar los datos para la columna solicitada
    values = df[column].values
    X, y = [], []
    for i in range(N_LAGS, len(values) - N_FORECAST + 1):
        X.append(values[i - N_LAGS:i])
        y.append(values[i:i + N_FORECAST])
    X = np.array(X)
    y = np.array(y)

    # 3️⃣ Entrenar modelo multi-output (ligero)
    model = MultiOutputRegressor(RandomForestRegressor(n_estimators=50, random_state=42))
    model.fit(X, y)

    # 4️⃣ Predecir los próximos 7 días
    last_values = values[-N_LAGS:].reshape(1, -1)
    predictions = model.predict(last_values)[0]

    # 5️⃣ Devolver como JSON
    return {"column": column, "predictions_next_7_days": predictions.tolist()}
