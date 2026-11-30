
import numpy as np
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.write("# Predicción de temperatura")

st.image("temperaturas.jpeg", caption="Temperatura en México")

st.header("Datos de la predicción")

df = pd.read_csv("TemperaturasMexico.csv")

def user_input_features():

    mes = st.number_input("Mes:", min_value=1, max_value=12, value=1)

    anio = st.number_input("Año:", min_value=1900, max_value=2050, value=2027)

    ciudad = st.selectbox("Ciudad:", ["Acapulco", "Acuña", "Aguascalientes"])

    if ciudad == "Acapulco":
        ciudad = 0
    elif ciudad == "Acuña":
        ciudad = 1
    else:
        ciudad = 2

    user_input_data = {
        "Month": mes,
        "Year": anio,
        "City": ciudad
    }

    features = pd.DataFrame(user_input_data, index=[0])

    return features

datos = user_input_features()

X = df[["Month", "Year", "City"]]
y = df["AverageTemperature"]

modelo = LinearRegression()
modelo.fit(X, y)

prediccion = modelo.predict(datos)

st.header("Temperatura esperada")
st.write(round(prediccion[0], 2), "°C")
