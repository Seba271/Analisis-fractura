# Análisis contextual y predictivo

En la entrega académica, el “agente” se puede interpretar como el flujo que
toma una decisión condicionada por el contexto de la radiografía:

1. **Percepción:** recibe una imagen de rayos X.
2. **Contexto anatómico:** identifica si corresponde a codo, mano u hombro.
3. **Modelo especializado:** usa el modelo de esa parte para decidir entre
   radiografía normal o fractura.
4. **Decisión:** informa la parte identificada, la confianza y si probablemente
   existe una lesión visible.

`prediction_test.py` simula y evalúa esas decisiones sobre `test/`. Reporta
por separado la precisión de la parte anatómica y la precisión de la decisión
sobre fractura; así se puede comprobar si el agente tomó una buena decisión en
cada etapa.

## Alcance real

El proyecto original no identifica subtipos clínicos de fractura. Clasifica la
parte del cuerpo y luego la presencia o ausencia de fractura. La salida es una
**ayuda experimental** y no un diagnóstico médico.

## Sobre `Contextual.rar`

Ese archivo es un prototipo independiente que clasifica imágenes de manos en
`normal`, `inflamación` y `lesión`. Está en español, pero no coincide con el
flujo oficial de dos etapas ni con la estructura de modelos del proyecto
principal, por lo que se dejó fuera de esta entrega como aplicación principal.
