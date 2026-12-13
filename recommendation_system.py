# recommendation_system.py
# Modelo de recomendación de películas por género - Sherley Abarzúa

# 1. Dataset de catálogo audiovisual (duracion en minutos, puntuacion, edad minima)
catalogo_peliculas = {
    'duracion_min': [85, 135, 90, 140, 95, 148, 100, 155, 105, 165],
    'puntuacion': [6.5, 8.2, 6.8, 8.5, 7.0, 8.7, 7.1, 8.9, 7.2, 9.2],
    'edad_minima': [7, 14, 7, 14, 12, 16, 12, 16, 12, 16],
    'genero': [
        'Comedia', 'Ciencia Ficcion', 'Comedia', 'Ciencia Ficcion', 'Comedia',
        'Ciencia Ficcion', 'Comedia', 'Ciencia Ficcion', 'Comedia', 'Ciencia Ficcion'
    ]
}

# 2. Preparación de las variables predictoras y objetivo
caracteristicas = [
    (duracion, puntuacion, edad)
    for duracion, puntuacion, edad in zip(
        catalogo_peliculas['duracion_min'],
        catalogo_peliculas['puntuacion'],
        catalogo_peliculas['edad_minima']
    )
]
etiquetas = catalogo_peliculas['genero']

# 3. Separación fija en conjunto de entrenamiento (80%) y validación (20%)
datos = list(zip(caracteristicas, etiquetas))
indice_validacion = {1, 6}
datos_entrenamiento = [dato for indice, dato in enumerate(datos) if indice not in indice_validacion]
datos_validacion = [dato for indice, dato in enumerate(datos) if indice in indice_validacion]

# Clasificación por vecino más cercano, normalizando cada característica
def distancia(ejemplo_a, ejemplo_b):
    escalas = (160.0, 10.0, 16.0)
    return sum(
        ((valor_a - valor_b) / escala) ** 2
        for valor_a, valor_b, escala in zip(ejemplo_a, ejemplo_b, escalas)
    ) ** 0.5

def predecir(ejemplo):
    vecino = min(datos_entrenamiento, key=lambda dato: distancia(ejemplo, dato[0]))
    return vecino[1]

# 4. Evaluación de exactitud del modelo
predicciones = [predecir(ejemplo) for ejemplo, _ in datos_validacion]
etiquetas_reales = [etiqueta for _, etiqueta in datos_validacion]
aciertos = sum(prediccion == real for prediccion, real in zip(predicciones, etiquetas_reales))
exactitud = aciertos / len(datos_validacion)
print(f"Exactitud del clasificador: {exactitud * 100:.2f}%")

# 5. Función de recomendación según preferencias del usuario
def sugerir_pelicula(duracion, puntuacion, edad):
    return predecir((duracion, puntuacion, edad))

# Prueba de recomendación
genero_sugerido = sugerir_pelicula(150, 8.8, 16)
print(f"Género recomendado para el usuario: {genero_sugerido}")