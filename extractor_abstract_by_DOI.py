import pandas as pd
import requests
import time

def reconstruir_abstract(indice_invertido):
    """Reconstruye el texto legible a partir del índice invertido de OpenAlex."""
    if not indice_invertido:
        return None
    
    palabras = []
    for palabra, posiciones in indice_invertido.items():
        for pos in posiciones:
            palabras.append((pos, palabra))
            
    # Ordenar por la posición original y unir con espacios
    palabras.sort(key=lambda x: x[0])
    return " ".join([p[1] for p in palabras])

def obtener_abstract_openalex(doi):
    """Consulta la API de OpenAlex para un DOI específico."""
    # Limpiar prefijos si existen
    doi_limpio = doi.replace('https://doi.org/', '').replace('http://dx.doi.org/', '').strip()
    url = f"https://api.openalex.org/works/https://doi.org/{doi_limpio}"
    
    try:
        respuesta = requests.get(url, timeout=10)
        if respuesta.status_code == 200:
            data = respuesta.json()
            indice = data.get("abstract_inverted_index")
            return reconstruir_abstract(indice)
    except Exception as e:
        pass
    
    return None

def procesar_csv_dois(archivo_entrada, archivo_salida):
    """Lee el CSV, extrae abstracts y guarda un nuevo archivo."""
    # Cambia el separador si tu CSV usa punto y coma (sep=';')
    df = pd.read_csv(archivo_entrada)
    
    # Asegúrate de que la columna se llame exactamente 'DOI'
    if 'DOI' not in df.columns:
        print("Error: El archivo no contiene una columna llamada 'DOI'.")
        return

    print(f"Iniciando extracción para {len(df)} registros...")
    abstracts_recuperados = []

    for index, row in df.iterrows():
        doi = str(row['DOI'])
        
        if pd.isna(doi) or doi.strip().lower() == 'nan':
            abstracts_recuperados.append("Sin DOI en origen")
            continue
            
        print(f"Procesando [{index + 1}/{len(df)}]: {doi}")
        abstract = obtener_abstract_openalex(doi)
        
        abstracts_recuperados.append(abstract if abstract else "Abstract no disponible")
        
        # Pausa para respetar los límites de la API pública (máx 10 req/segundo)
        time.sleep(0.15)

    # Añadir los resultados al DataFrame original
    df['Abstract_Extraido'] = abstracts_recuperados
    
    # Exportar el resultado
    df.to_csv(archivo_salida, index=False, encoding='utf-8-sig')
    print(f"\nProceso completado. Archivo guardado como: {archivo_salida}")

# EJECUCIÓN
# Cambia los nombres por la ruta de tus archivos reales
archivo_origen = "code/data/DOI.csv"
archivo_destino = "code/data/lista_con_abstracts.csv"

procesar_csv_dois(archivo_origen, archivo_destino)