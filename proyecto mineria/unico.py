import pandas as pd
import numpy as np
import unicodedata
import re

def normalizar_texto(s):
    """Quita espacios, acentos y pasa a minúsculas."""
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if s == "":
        return np.nan
    s = re.sub(r"\s+", " ", s)
    nfkd = unicodedata.normalize("NFKD", s)
    sin_acentos = "".join(c for c in nfkd if not unicodedata.combining(c))
    return sin_acentos.lower()

def estandarizar_columnas_ciudad_pais(df):
    """
    Asegura que el DataFrame tenga columnas 'Ciudad' y 'Pais'
    sin importar cómo se llamen originalmente.
    """
    columnas = {c.lower(): c for c in df.columns}

    posibles_ciudad = ["ciudad", "city", "ciudad_oferta", "ciudad_perfil"]
    posibles_pais   = ["pais", "país", "country"]

    col_ciudad = None
    col_pais = None

    for cand in posibles_ciudad:
        if cand in columnas:
            col_ciudad = columnas[cand]
            break

    for cand in posibles_pais:
        if cand in columnas:
            col_pais = columnas[cand]
            break

    if col_ciudad is not None and col_ciudad != "Ciudad":
        df.rename(columns={col_ciudad: "Ciudad"}, inplace=True)
    if col_pais is not None and col_pais not in ["Pais", "País"]:
        df.rename(columns={col_pais: "Pais"}, inplace=True)
    elif col_pais == "País":
        df.rename(columns={"País": "Pais"}, inplace=True)

    return df

def normalizar_ciudad_pais(df):
    """
    Normaliza los valores de Ciudad y Pais:
    - Quita acentos y pone en minúsculas para mapear.
    - Usa diccionario de equivalencias (Bogotá, bogota, etc.).
    - Deja el valor final bonito (sin acentos y con mayúscula inicial).
    """
    if "Ciudad" not in df.columns or "Pais" not in df.columns:
        return df  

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

    ciudad_norm = df["Ciudad"].apply(normalizar_texto)
    df["Ciudad"] = ciudad_norm.map(mapa_ciudades).fillna(df["Ciudad"])

    pais_norm = df["Pais"].apply(normalizar_texto)
    df["Pais"] = pais_norm.map(mapa_paises).fillna(df["Pais"])

    df["Ciudad"] = df["Ciudad"].astype(str).str.strip().str.title()
    df["Pais"]   = df["Pais"].astype(str).str.strip().str.title()

    return df

def agregar_prefijo_excepto_claves(df, prefijo, claves=("Ciudad", "Pais")):
    """Agrega un prefijo a todas las columnas excepto las claves indicadas."""
    nuevas_cols = {}
    for c in df.columns:
        if c not in claves:
            nuevas_cols[c] = f"{prefijo}{c}"
    return df.rename(columns=nuevas_cols)

def convertir_floats_a_enteros(df):
    """
    Convierte columnas float a enteros cuando todos los valores no nulos
    son equivalentes a un entero (23.0 -> 23).
    """
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            serie = df[col].dropna()
            if len(serie) == 0:
                continue
            
            if np.all(np.isclose(serie % 1, 0)):
                df[col] = df[col].astype("Int64")
    return df

def unificar_fechas(df):
    """
    Detecta columnas de fecha por nombre (contengan 'fecha' o 'date')
    y las formatea a 'YYYY-MM-DD'.
    """
    posibles_fecha = [
        c for c in df.columns
        if "fecha" in c.lower() or "date" in c.lower()
    ]

    for col in posibles_fecha:
        df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
        df[col] = df[col].dt.strftime("%Y-%m-%d")
    return df

def normalizar_nombres(df):
    """
    Columnas que sean de nombres (contengan 'nombre' o 'name') se dejan
    en formato título y sin espacios extra.
    """
    cols_nombres = [
        c for c in df.columns
        if "nombre" in c.lower() or "name" in c.lower()
    ]

    for col in cols_nombres:
        df[col] = df[col].where(
            df[col].isna(),
            df[col].astype(str).str.strip().str.title()
        )
    return df



df_skill = pd.read_csv("skill_profiles_limpio.csv")   
df_jobs  = pd.read_csv("tech_jobs_limpio.csv")        
df_inv   = pd.read_csv("dataset_limpio.csv")          


df_inv   = estandarizar_columnas_ciudad_pais(df_inv)
df_skill = estandarizar_columnas_ciudad_pais(df_skill)
df_jobs  = estandarizar_columnas_ciudad_pais(df_jobs)

df_inv   = normalizar_ciudad_pais(df_inv)
df_skill = normalizar_ciudad_pais(df_skill)
df_jobs  = normalizar_ciudad_pais(df_jobs)


def limpieza_basica(df):

    cols_texto = df.select_dtypes(include=["object"]).columns
    for col in cols_texto:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)
    
    df = df.dropna(how="all")
    
    df = df.drop_duplicates()
    return df

df_inv   = limpieza_basica(df_inv)
df_skill = limpieza_basica(df_skill)
df_jobs  = limpieza_basica(df_jobs)

df_inv_pref   = agregar_prefijo_excepto_claves(df_inv,   "INV_")
df_skill_pref = agregar_prefijo_excepto_claves(df_skill, "SKILL_")
df_jobs_pref  = agregar_prefijo_excepto_claves(df_jobs,  "JOB_")


df_merged = df_jobs_pref.merge(
    df_inv_pref,
    on=["Ciudad", "Pais"],
    how="outer"
)

df_merged = df_merged.merge(
    df_skill_pref,
    on=["Ciudad", "Pais"],
    how="outer"
)

df_merged = convertir_floats_a_enteros(df_merged)
df_merged = unificar_fechas(df_merged)
df_merged = normalizar_nombres(df_merged)

df_merged = df_merged.drop_duplicates()
df_merged = df_merged.reset_index(drop=True)


ruta_salida = "datasets_unificados_limpios.csv"
df_merged.to_csv(ruta_salida, index=False)
print(f"Dataset unificado y limpio guardado en: {ruta_salida}")