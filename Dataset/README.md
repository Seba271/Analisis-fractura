# Dataset

El dataset completo no se incluye por su tamaño. El código espera una
estructura de entrenamiento y prueba con esta forma:

```text
Dataset/
├── train/
│   ├── Elbow/patient.../study1_positive/*.png
│   ├── Hand/patient.../study1_negative/*.png
│   └── Shoulder/patient.../study1_positive/*.png
├── valid/
└── test/
```

Las etiquetas `positive` y `negative` se convierten a `fractured` y `normal`
durante el entrenamiento. Usa únicamente datos con licencia compatible y
respeta las condiciones del conjunto MURA si decides utilizarlo.
