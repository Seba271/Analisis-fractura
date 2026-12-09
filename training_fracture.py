import numpy as np
import pandas as pd
import os.path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.optimizers import Adam


# load images to build and train the model
#                       ....                                     /    img1.jpg
#             test      Hand            patient0000   positive  --   img2.png
#           /                /                         \    .....
#   Dataset   -         Elbow  ------   patient0001
#           \ train               \         /                           img1.png
#                       Shoulder        patient0002     negative --      img2.jpg
#                       ....                   \
#

def load_path(path, part):
    """
    Carga el dataset de rayos X
    Args:
        path: Ruta al directorio del dataset
        part: Parte del cuerpo a analizar
    Returns:
        Lista de diccionarios con información de las imágenes
    """
    dataset = []
    for folder in os.listdir(path):
        folder = path + '/' + str(folder)
        if os.path.isdir(folder):
            for body in os.listdir(folder):
                if body == part:
                    body_part = body
                    path_p = folder + '/' + str(body)
                    for id_p in os.listdir(path_p):
                        patient_id = id_p
                        path_id = path_p + '/' + str(id_p)
                        for lab in os.listdir(path_id):
                            # Clasificación de imágenes como fracturadas o normales
                            if lab.split('_')[-1] == 'positive':
                                label = 'fractured'
                            elif lab.split('_')[-1] == 'negative':
                                label = 'normal'
                            path_l = path_id + '/' + str(lab)
                            for img in os.listdir(path_l):
                                img_path = path_l + '/' + str(img)
                                dataset.append(
                                    {
                                        'body_part': body_part,
                                        'patient_id': patient_id,
                                        'label': label,
                                        'image_path': img_path
                                    }
                                )
    return dataset


# this function get part and know what kind of part to train, save model and save plots
def trainPart(part):
    """
    Entrena el modelo para una parte específica del cuerpo
    Args:
        part: Parte del cuerpo a entrenar (Elbow, Hand, Shoulder)
    """
    # Configuración de rutas y carga de datos
    THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
    image_dir = THIS_FOLDER + '/Dataset/'
    data = load_path(image_dir, part)
    labels = []
    filepaths = []

    # Preparación de etiquetas para el dataframe
    for row in data:
        labels.append(row['label'])
        filepaths.append(row['image_path'])

    filepaths = pd.Series(filepaths, name='Filepath').astype(str)
    labels = pd.Series(labels, name='Label')
    images = pd.concat([filepaths, labels], axis=1)

    # División del dataset: 90% entrenamiento, 10% prueba
    train_df, test_df = train_test_split(images, train_size=0.9, shuffle=True, random_state=1)

    # Configuración de generadores de datos para preprocesamiento de imágenes
    train_generator = tf.keras.preprocessing.image.ImageDataGenerator(
        horizontal_flip=True,
        preprocessing_function=tf.keras.applications.resnet50.preprocess_input,
        validation_split=0.2)

    test_generator = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.resnet50.preprocess_input)

    # Configuración de generadores para entrenamiento, validación y prueba
    train_images = train_generator.flow_from_dataframe(
        dataframe=train_df,
        x_col='Filepath',
        y_col='Label',
        target_size=(224, 224),
        color_mode='rgb',
        class_mode='categorical',
        batch_size=64,
        shuffle=True,
        seed=42,
        subset='training'
    )

    val_images = train_generator.flow_from_dataframe(
        dataframe=train_df,
        x_col='Filepath',
        y_col='Label',
        target_size=(224, 224),
        color_mode='rgb',
        class_mode='categorical',
        batch_size=64,
        shuffle=True,
        seed=42,
        subset='validation'
    )

    test_images = test_generator.flow_from_dataframe(
        dataframe=test_df,
        x_col='Filepath',
        y_col='Label',
        target_size=(224, 224),
        color_mode='rgb',
        class_mode='categorical',
        batch_size=32,
        shuffle=False
    )

    # Configuración del modelo ResNet50 preentrenado
    pretrained_model = tf.keras.applications.resnet50.ResNet50(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg')

    # Congelar las capas del modelo preentrenado para mejor rendimiento
    pretrained_model.trainable = False

    # Construcción de la arquitectura del modelo
    inputs = pretrained_model.input
    x = tf.keras.layers.Dense(128, activation='relu')(pretrained_model.output)
    x = tf.keras.layers.Dense(50, activation='relu')(x)
    outputs = tf.keras.layers.Dense(2, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)

    print("-------Entrenando " + part + "-------")

    # Compilación del modelo con optimizador Adam
    model.compile(optimizer=Adam(learning_rate=0.0001), 
                 loss='categorical_crossentropy', 
                 metrics=['accuracy'])

    # Configuración de early stopping para evitar overfitting
    callbacks = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=3, 
        restore_best_weights=True)
    
    # Entrenamiento del modelo
    history = model.fit(train_images, 
                       validation_data=val_images, 
                       epochs=25, 
                       callbacks=[callbacks])

    # Guardado del modelo entrenado
    model.save(THIS_FOLDER + "/weights/ResNet50_" + part + "_frac.h5")
    
    # Evaluación del modelo
    results = model.evaluate(test_images, verbose=0)
    print(part + " Resultados:")
    print(results)
    print(f"Precisión de prueba: {np.round(results[1] * 100, 2)}%")

    # Generación y guardado de gráficos de precisión
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Precisión del modelo')
    plt.ylabel('Precisión')
    plt.xlabel('Época')
    plt.legend(['Entrenamiento', 'Validación'], loc='upper left')
    figAcc = plt.gcf()
    my_file = os.path.join(THIS_FOLDER, "./plots/FractureDetection/" + part + "/_Accuracy.jpeg")
    figAcc.savefig(my_file)
    plt.clf()

    # Generación y guardado de gráficos de pérdida
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Pérdida del modelo')
    plt.ylabel('Pérdida')
    plt.xlabel('Época')
    plt.legend(['Entrenamiento', 'Validación'], loc='upper left')
    figAcc = plt.gcf()
    my_file = os.path.join(THIS_FOLDER, "./plots/FractureDetection/" + part + "/_Loss.jpeg")
    figAcc.savefig(my_file)
    plt.clf()


# Lista de partes del cuerpo a entrenar
categories_parts = ["Elbow", "Hand", "Shoulder"]

# Entrenamiento del modelo para cada parte del cuerpo
for category in categories_parts:
    print(f"\nIniciando entrenamiento para {category}...")
    trainPart(category)
    print(f"Entrenamiento completado para {category}\n")
