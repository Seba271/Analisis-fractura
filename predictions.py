"""Predicción en dos etapas para radiografías óseas.

La primera etapa identifica la parte del cuerpo y la segunda carga el modelo
especializado para decidir si la radiografía es normal o presenta fractura.
Los modelos se cargan de forma diferida para que el resto del proyecto pueda
consultarse y probarse sin tener los archivos .h5 instalados todavía.
"""

from pathlib import Path

import numpy as np


CARPETA_PROYECTO = Path(__file__).resolve().parent
RUTAS_MODELOS = {
    "Parts": CARPETA_PROYECTO / "weights" / "ResNet50_BodyParts.h5",
    "Elbow": CARPETA_PROYECTO / "weights" / "ResNet50_Elbow_frac.h5",
    "Hand": CARPETA_PROYECTO / "weights" / "ResNet50_Hand_frac.h5",
    "Shoulder": CARPETA_PROYECTO / "weights" / "ResNet50_Shoulder_frac.h5",
}

CATEGORIAS_PARTES = ("Elbow", "Hand", "Shoulder")
CATEGORIAS_ESTADO = ("fractured", "normal")
_MODELOS_CARGADOS = {}


def _cargar_dependencias():
    """Importa TensorFlow solo cuando realmente se necesita predecir."""
    try:
        import tensorflow as tf
        from tensorflow.keras.utils import img_to_array, load_img
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow no está instalado. Ejecuta: pip install -r requirements.txt"
        ) from error
    return tf, load_img, img_to_array


def cargar_modelo(nombre):
    """Carga y conserva en memoria el modelo solicitado."""
    if nombre not in RUTAS_MODELOS:
        raise ValueError(f"Modelo no reconocido: {nombre}")
    if nombre not in _MODELOS_CARGADOS:
        ruta = RUTAS_MODELOS[nombre]
        if not ruta.exists():
            raise FileNotFoundError(
                f"No se encontró {ruta.name}. Copia los modelos en la carpeta weights/."
            )
        tf, _, _ = _cargar_dependencias()
        _MODELOS_CARGADOS[nombre] = tf.keras.models.load_model(ruta)
    return _MODELOS_CARGADOS[nombre]


def _preparar_imagen(ruta_imagen):
    """Convierte una radiografía al formato de entrada de ResNet50."""
    ruta = Path(ruta_imagen)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró la imagen: {ruta}")
    _, load_img, img_to_array = _cargar_dependencias()
    imagen = load_img(ruta, target_size=(224, 224))
    arreglo = img_to_array(imagen)
    return np.expand_dims(arreglo, axis=0)


def predecir_con_confianza(ruta_imagen, nombre_modelo="Parts"):
    """Devuelve código, etiqueta en español e índice de confianza."""
    modelo = cargar_modelo(nombre_modelo)
    imagen = _preparar_imagen(ruta_imagen)
    probabilidades = np.asarray(modelo.predict(imagen, verbose=0))[0]
    indice = int(np.argmax(probabilidades))

    if nombre_modelo == "Parts":
        codigo = CATEGORIAS_PARTES[indice]
        etiqueta = {"Elbow": "Codo", "Hand": "Mano", "Shoulder": "Hombro"}[codigo]
    else:
        codigo = CATEGORIAS_ESTADO[indice]
        etiqueta = "Fractura detectada" if codigo == "fractured" else "Sin fractura detectada"

    return {"codigo": codigo, "etiqueta": etiqueta, "confianza": float(probabilidades[indice])}


def analizar_imagen(ruta_imagen):
    """Ejecuta la decisión contextual de dos etapas sobre una radiografía."""
    parte = predecir_con_confianza(ruta_imagen, "Parts")
    estado = predecir_con_confianza(ruta_imagen, parte["codigo"])
    decision = (
        "Probablemente lesionado"
        if estado["codigo"] == "fractured"
        else "Probablemente sin lesión visible"
    )
    return {"parte": parte, "estado": estado, "decision": decision}


def predict(img, model="Parts"):
    """Mantiene la API original y devuelve la etiqueta técnica del proyecto."""
    return predecir_con_confianza(img, model)["codigo"]
