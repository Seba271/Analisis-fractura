"""Evalúa la toma de decisiones del agente sobre un conjunto de prueba."""

from pathlib import Path

from predictions import analizar_imagen


ETIQUETAS_PARTES = {"Elbow": "Codo", "Hand": "Mano", "Shoulder": "Hombro"}
ETIQUETAS_ESTADO = {"fractured": "fracturada", "normal": "normal"}


def cargar_dataset(ruta):
    """Lee la estructura test/Parte/Estado/imagen."""
    dataset = []
    for parte in sorted(Path(ruta).iterdir()):
        if not parte.is_dir():
            continue
        for estado in sorted(parte.iterdir()):
            if not estado.is_dir():
                continue
            for imagen in sorted(estado.iterdir()):
                if imagen.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    dataset.append({"parte": parte.name, "estado": estado.name, "ruta": imagen})
    return dataset


def evaluar(dataset):
    """Imprime resultados y devuelve aciertos de cada etapa."""
    aciertos_parte = 0
    aciertos_estado = 0
    print(f"{'Imagen':28} {'Parte real':14} {'Parte predicha':18} {'Estado real':14} Estado predicho")
    print("-" * 100)
    for muestra in dataset:
        resultado = analizar_imagen(muestra["ruta"])
        parte_predicha = resultado["parte"]["codigo"]
        estado_predicho = resultado["estado"]["codigo"]
        aciertos_parte += parte_predicha == muestra["parte"]
        aciertos_estado += estado_predicho == muestra["estado"]
        print(f"{muestra['ruta'].name:28} {ETIQUETAS_PARTES.get(muestra['parte'], muestra['parte']):14} {resultado['parte']['etiqueta']:18} {ETIQUETAS_ESTADO.get(muestra['estado'], muestra['estado']):14} {resultado['estado']['etiqueta']}")

    total = len(dataset)
    if total == 0:
        print("No se encontraron imágenes en el conjunto de prueba.")
        return {"total": 0, "precision_parte": 0, "precision_estado": 0}
    precision_parte = aciertos_parte / total * 100
    precision_estado = aciertos_estado / total * 100
    print(f"\nPrecisión de identificación de parte: {precision_parte:.2f}%")
    print(f"Precisión de decisión sobre fractura: {precision_estado:.2f}%")
    return {"total": total, "precision_parte": precision_parte, "precision_estado": precision_estado}


if __name__ == "__main__":
    carpeta_prueba = Path(__file__).resolve().parent / "test"
    evaluar(cargar_dataset(carpeta_prueba))
