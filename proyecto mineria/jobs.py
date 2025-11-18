import pandas as pd
import numpy as np
import unicodedata
import re

ruta_entrada = "tech_jobs.csv"            
ruta_salida  = "tech_jobs_limpio.csv"    

df = pd.read_csv(ruta_entrada)

cols_texto = df.select_dtypes(include=["object"]).columns

for col in cols_texto:
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].replace(r'^\s*$', np.nan, regex=True)

df = df.dropna(how="all")

df = df.drop_duplicates()

def normalizar_texto(s):
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if s == "":
        return np.nan

    s = re.sub(r"\s+", " ", s)

    nfkd = unicodedata.normalize("NFKD", s)
    sin_acentos = "".join([c for c in nfkd if not unicodedata.combining(c)])

    return sin_acentos.lower()

columnas_a_unificar = ["Ciudad", "País", "Pais"]
columnas_a_unificar = [c for c in columnas_a_unificar if c in df.columns]

mapa_ciudades = {
    "bogota": "Bogota",
    "bogota dc": "Bogota",
    "bogota d.c": "Bogota",
    "bogota, colombia": "Bogota",

    "medellin": "Medellin",
    "medellin, colombia": "Medellin",

    "cali": "Cali",
}

mapa_paises = {
    "colombia": "Colombia",
    "colombia.": "Colombia",
    "usa": "Estados Unidos",
    "estados unidos": "Estados Unidos",
}

for col in columnas_a_unificar:
    col_norm = col + "_norm"
    df[col_norm] = df[col].apply(normalizar_texto)

    if "ciudad" in col.lower():
        mapa = mapa_ciudades
    else:
        mapa = mapa_paises

    df[col] = df[col_norm].map(mapa).fillna(df[col])
    df.drop(columns=[col_norm], inplace=True)

columnas_enteras = [
    "Año", "Ano", "Year", "Anio", "anio",
    "Años_Experiencia", "Anos_Experiencia", "Experiencia_Requerida_Anios"
]
columnas_enteras = [c for c in columnas_enteras if c in df.columns]

for col in columnas_enteras:
    df[col] = pd.to_numeric(df[col], errors='coerce').astype("Int64")

if "Salario_Anual_USD" in df.columns:
    df["Salario_Anual_USD"] = (
        df["Salario_Anual_USD"]
        .astype(str)
        .str.replace(r"[^0-9]", "", regex=True)  
    )
    df["Salario_Anual_USD"] = pd.to_numeric(
        df["Salario_Anual_USD"], errors="coerce"
    ).astype("Int64")

df.to_csv(ruta_salida, index=False)
print(f"✅ Dataset limpio guardado en: {ruta_salida}")
