# Detección de fracturas óseas

Proyecto académico para analizar radiografías mediante deep learning. La
aplicación usa una decisión predictiva en dos etapas:

1. identifica la parte anatómica —**codo, mano u hombro**—;
2. selecciona el modelo especializado de esa parte y decide entre
   **fractura** y **normal**.

![Flujo de decisión predictiva](docs/flujo-predictivo.svg)

> **Aviso:** es un prototipo experimental para fines académicos. No reemplaza
> la evaluación de un profesional de la salud ni constituye un diagnóstico.

## ¿Cuál archivo era el oficial?

La revisión de los tres archivos entregados dejó esta identificación:

| Archivo | Evidencia | Resultado |
| --- | --- | --- |
| `Bone-Fracture-Detection-master (1).zip` | README e instrucciones en español, interfaz traducida, historial de Git y remoto `Seba271/Analisis-fractura` | **Proyecto oficial** |
| `Bone-Fracture-Detection-master.zip` | Versión base en inglés, sin la adaptación académica en español | Proyecto de referencia |
| `Contextual.rar` | Prototipo separado de manos con clases `normal`, `inflamación` y `lesión` | No es el flujo oficial |

El ZIP oficial conserva la idea que recordabas como análisis contextual: la
segunda predicción depende de la primera. Para evaluar si el agente tomó buenas
decisiones, ejecuta `prediction_test.py`; reporta por separado el acierto de la
parte anatómica y el acierto de la decisión sobre fractura. La explicación
completa está en [`docs/analisis-contextual.md`](docs/analisis-contextual.md).

## Evidencia visual

### Arquitectura del sistema

![Arquitectura](images/Architecture.png)

### Interfaz y reglas

| Pantalla principal | Reglas de uso |
| --- | --- |
| ![Interfaz](images/GUI/main.png) | ![Reglas](images/GUI/Rules.png) |

### Ejemplos de resultados

![Resultado de predicción](docs/ejemplos/firstRes.png)
![Segundo resultado](docs/ejemplos/secRes.png)

Las gráficas de entrenamiento están en [`plots/`](plots/), incluyendo precisión,
pérdida y predicciones de prueba.

## Requisitos

- Windows recomendado
- Python **3.8.10**
- Visual Studio Build Tools con soporte para C++
- Los paquetes de [`requirements.txt`](requirements.txt)
- Los cuatro modelos entrenados `.h5` (no se suben al repositorio por tamaño)

## Instalación

```powershell
py -3.8 -m venv env
.\env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Después copia los modelos desde el ZIP oficial siguiendo
[`weights/README.md`](weights/README.md). No se incluye el dataset completo;
su estructura esperada está descrita en [`Dataset/README.md`](Dataset/README.md).

## Ejecución

Para abrir la interfaz:

```powershell
python mainGUI.py
```

Para evaluar el agente sobre un conjunto de prueba:

```powershell
python prediction_test.py
```

La aplicación muestra la parte anatómica, la confianza de cada modelo, el
estado estimado y una decisión contextual en español. La salida técnica
conserva los nombres de carpeta originales (`Elbow`, `Hand`, `Shoulder`,
`fractured`, `normal`) para que el código de entrenamiento siga siendo
compatible.

## Estructura

```text
Analisis-fractura/
├── Dataset/                 # Solo instrucciones; dataset excluido por tamaño
├── docs/                    # Análisis contextual y diagrama en español
├── images/                  # Imágenes explicativas de la interfaz
├── plots/                   # Gráficas de entrenamiento y prueba
├── weights/                 # Instrucciones; modelos .h5 excluidos
├── mainGUI.py               # Interfaz gráfica en español
├── predictions.py           # Predicción contextual de dos etapas
├── prediction_test.py       # Evaluación del agente
├── training_parts.py        # Entrenamiento de la parte anatómica
└── training_fracture.py     # Entrenamiento de modelos por parte
```

## Origen y uso responsable

El trabajo parte de una implementación de detección de fracturas basada en
ResNet50 y fue adaptado para la entrega académica en español. Antes de una
distribución pública definitiva, confirma la licencia del código de referencia
y las condiciones de uso del dataset MURA. Evita subir radiografías con datos
personales o identificables.
