from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# 🔹 Cargar el modelo multisalida
carpeta_proyecto = os.path.dirname(os.path.abspath(__file__))
ruta_modelo = os.path.join(carpeta_proyecto, "modelo_entrenado.pkl")
model = joblib.load(ruta_modelo)

# 🔹 Crear la API
app = FastAPI(title="API Predicción Calidad del Aire")

# 🔹 Definir los datos que recibirá la API
class DatosEntrada(BaseModel):
    MQ7: float
    MQ135: float
    PM1_0: float
    PM2_5: float
    PM10: float
    Temperatura: float
    Presion: float
    Altitud: float
    Año: int
    Mes: int
    Dia: int
    Hora: int
    Minuto: int

@app.post("/predict")
def predict(data: DatosEntrada):
    df = pd.DataFrame([data.dict()])
    pred = model.predict(df)
    
    # 🔹 Devolver todas las predicciones
    return {
        "MQ7": pred[0][0],
        "MQ135": pred[0][1],
        "PM1.0": pred[0][2],
        "PM2.5": pred[0][3],
        "PM10": pred[0][4],
        "Temperatura": pred[0][5],
        "Presion": pred[0][6],
        "Altitud": pred[0][7]
    }
