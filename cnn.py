import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import random
import os

# Carpeta donde se guardarán las imágenes generadas
IMAGES_DIR = './images/generated'
os.makedirs(IMAGES_DIR, exist_ok=True)

# =============================================================================
# MODELO CNN - ROBOT SIGUELÍNEAS CON ESP32
# Universidad Nororiental Privada Gran Mariscal de Ayacucho
# Asignatura: Robótica
# =============================================================================
# Este script entrena una Red Neuronal Convolucional (CNN) para clasificar
# imágenes capturadas por el ESP32-WROVER y determinar la posición de la línea.
# El modelo entrenado se despliega en el servidor que recibe las imágenes del robot.
# =============================================================================

# -----------------------------------------------------------------------------
# 1. DEFINICIÓN DE CLASES
# -----------------------------------------------------------------------------
# Cada clase representa la posición de la línea negra en la imagen capturada
# por la cámara montada en el robot:
#   - "centrada":  la línea está al centro → el robot avanza recto
#   - "izquierda": la línea se desvía a la izq → el robot gira a la izquierda
#   - "derecha":   la línea se desvía a la der → el robot gira a la derecha
#   - "ninguna":   no se detecta línea → el robot se detiene
class_names = ['centrada', 'izquierda', 'derecha', 'ninguna']
NUM_CLASSES = len(class_names)

# -----------------------------------------------------------------------------
# 2. PARÁMETROS DE IMAGEN
# -----------------------------------------------------------------------------
# El ESP32-WROVER captura imágenes JPEG a 320×240 px (FRAMESIZE_QVGA).
# Para reducir el costo computacional del entrenamiento y la inferencia,
# redimensionamos a 80×60. El canal es 1 (escala de grises), suficiente
# para detectar la línea negra sobre fondo blanco.
IMG_WIDTH  = 80
IMG_HEIGHT = 60
IMG_CHANNELS = 1   # escala de grises
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# -----------------------------------------------------------------------------
# 3. GENERACIÓN DE DATASET SINTÉTICO
# -----------------------------------------------------------------------------
# NOTA: En el despliegue real, este dataset debe reemplazarse con imágenes
# reales capturadas por el ESP32 mientras el robot recorre la pista.
# Aquí se generan imágenes sintéticas para demostrar el flujo de entrenamiento.
#
# Estructura esperada del dataset real (por ejemplo con ImageDataGenerator):
#   /dataset/
#       centrada/    ← fotos con la línea al centro
#       izquierda/   ← fotos con la línea desplazada a la izquierda
#       derecha/     ← fotos con la línea desplazada a la derecha
#       ninguna/     ← fotos sin línea visible

def generate_synthetic_image(label_index):
    """
    Genera una imagen sintética en escala de grises (80×60) que simula
    la vista de la cámara sobre la pista.
    - Fondo blanco (valor 1.0)
    - Línea negra vertical (valor 0.0) posicionada según la clase
    """
    img = np.ones((IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)  # fondo blanco
    line_width = 6  # ancho de la línea en píxeles

    if label_index == 0:   # centrada
        cx = IMG_WIDTH // 2
    elif label_index == 1:  # izquierda
        cx = IMG_WIDTH // 4
    elif label_index == 2:  # derecha
        cx = (IMG_WIDTH * 3) // 4
    else:                   # ninguna — sin línea
        return img.reshape(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

    # Dibuja la línea negra
    x_start = max(0, cx - line_width // 2)
    x_end   = min(IMG_WIDTH, cx + line_width // 2)
    img[:, x_start:x_end] = 0.0

    # Agrega ruido gaussiano para simular variaciones reales de iluminación
    noise = np.random.normal(0, 0.05, img.shape).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0)

    return img.reshape(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

def build_dataset(num_samples_per_class):
    """
    Construye el dataset completo con `num_samples_per_class` imágenes
    por cada una de las 4 clases. Retorna arrays de imágenes y etiquetas.
    Además guarda cada imagen como PNG en ./images/generated/<clase>/.
    """
    images, labels = [], []
    for label_idx in range(NUM_CLASSES):
        class_dir = os.path.join(IMAGES_DIR, class_names[label_idx])
        os.makedirs(class_dir, exist_ok=True)
        for i in range(num_samples_per_class):
            img = generate_synthetic_image(label_idx)
            images.append(img)
            labels.append(label_idx)
            # Guardar imagen en disco (valores 0-255 para PNG)
            img_path = os.path.join(class_dir, f'{i:04d}.png')
            plt.imsave(img_path, img.reshape(IMG_HEIGHT, IMG_WIDTH),
                       cmap='gray', vmin=0, vmax=1)
    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    # Mezclar aleatoriamente el dataset
    indices = np.random.permutation(len(images))
    return images[indices], labels[indices]

print("Generando dataset sintético...")
SAMPLES_PER_CLASS = 500
all_images, all_labels = build_dataset(SAMPLES_PER_CLASS)
print(f"  Imágenes guardadas en     : {IMAGES_DIR}/<clase>/0000.png … {SAMPLES_PER_CLASS-1:04d}.png")

# División 80% entrenamiento / 20% prueba
split = int(len(all_images) * 0.8)
train_images, train_labels = all_images[:split], all_labels[:split]
test_images,  test_labels  = all_images[split:], all_labels[split:]

print(f"  Imágenes de entrenamiento : {len(train_images)}")
print(f"  Imágenes de prueba        : {len(test_images)}")
print(f"  Shape de cada imagen      : {train_images[0].shape}")

# -----------------------------------------------------------------------------
# 4. CONSTRUCCIÓN DEL MODELO CNN
# -----------------------------------------------------------------------------
# La arquitectura sigue el mismo patrón del ejemplo de Fashion MNIST:
# bloques Conv2D + MaxPooling2D para extracción de características,
# seguidos de capas Dense para la clasificación final.
#
# Dado que las imágenes son pequeñas (80×60) y el problema es simple
# (4 clases bien diferenciadas), se usa una red más ligera que puede
# exportarse a TensorFlow Lite para ejecutarse en el servidor embebido.

model = models.Sequential()

# --- Bloque 1: detecta bordes y contrastes básicos (línea vs fondo) ---
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=INPUT_SHAPE))
# 32 filtros de 3×3 → detecta rasgos de bajo nivel como bordes verticales
model.add(layers.MaxPooling2D((2, 2)))
# Reduce la resolución a la mitad → menos parámetros, más robustez

# --- Bloque 2: detecta patrones más abstractos (forma y posición de la línea) ---
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

# --- Bloque 3: combinaciones de características de alto nivel ---
model.add(layers.Conv2D(64, (3, 3), activation='relu'))

# --- Cabeza clasificadora ---
model.add(layers.Flatten())           # aplana el tensor 3D a un vector 1D
model.add(layers.Dense(64, activation='relu'))  # capa densa intermedia
model.add(layers.Dropout(0.3))        # regularización para evitar sobreajuste
model.add(layers.Dense(NUM_CLASSES))  # salida: 4 logits (uno por clase)

print("\nCapas del Modelo:\n")
model.summary()

# -----------------------------------------------------------------------------
# 5. COMPILACIÓN Y ENTRENAMIENTO
# -----------------------------------------------------------------------------
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

EPOCHS = 15
print(f"\nEntrenando {EPOCHS} Epochs...")
history = model.fit(
    train_images, train_labels,
    epochs=EPOCHS,
    validation_data=(test_images, test_labels),
    batch_size=32
)

# -----------------------------------------------------------------------------
# 6. EVALUACIÓN DEL MODELO
# -----------------------------------------------------------------------------
print("\nEvaluando el Modelo...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f"\nPrecisión del Modelo Utilizando las Imágenes de Prueba: {round(test_acc, 4)}\n")

# -----------------------------------------------------------------------------
# 7. MODELO DE PROBABILIDAD Y PREDICCIONES
# -----------------------------------------------------------------------------
# Se agrega una capa Softmax para convertir los logits en probabilidades
# interpretables (la suma de las 4 probabilidades es siempre 1.0).
print("Creando Modelo de Probabilidad...")
probability_model = tf.keras.Sequential([model, layers.Softmax()])

print("Generando Predicciones...")
predictions = probability_model.predict(test_images)

# -----------------------------------------------------------------------------
# 8. VISUALIZACIÓN DE RESULTADOS
# -----------------------------------------------------------------------------
# Se eligen 16 imágenes aleatorias del set de prueba y se muestra:
#   - La imagen capturada (simulada)
#   - La predicción del modelo
#   - La clase real
# Las predicciones correctas se muestran en verde y las incorrectas en rojo.

random_indexes = random.sample(range(len(test_images)), 16)
plt.figure(figsize=(12, 8))
guess_count = 0

for i, image_index in enumerate(random_indexes):
    prediction  = class_names[np.argmax(predictions[image_index])]
    real_class  = class_names[test_labels[image_index]]
    is_correct  = prediction == real_class
    if is_correct:
        guess_count += 1

    plt.subplot(4, 4, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(test_images[image_index].reshape(IMG_HEIGHT, IMG_WIDTH),
               cmap=plt.cm.binary, vmin=0, vmax=1)
    color = 'green' if is_correct else 'red'
    plt.xlabel(f"Pred: {prediction}\nReal: {real_class}", color=color, fontsize=8)

print(f"{guess_count}/{len(random_indexes)} Resultados Correctos en la Muestra")
plt.suptitle("Predicciones del Modelo CNN - Robot Siguelíneas", fontsize=13)
plt.subplots_adjust(hspace=0.6, wspace=0.3)
predicciones_path = os.path.join(IMAGES_DIR, 'predicciones.png')
plt.savefig(predicciones_path, dpi=150, bbox_inches='tight')
print(f"Imagen guardada en: {predicciones_path}")
plt.show()

# -----------------------------------------------------------------------------
# 9. GRÁFICAS DE ENTRENAMIENTO
# -----------------------------------------------------------------------------
# Se grafica la precisión y la pérdida a lo largo de los epochs para
# verificar que el modelo converge y no hay sobreajuste (overfitting).
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['accuracy'],     label='Entrenamiento')
ax1.plot(history.history['val_accuracy'], label='Validación')
ax1.set_title('Precisión por Epoch')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Precisión')
ax1.legend()

ax2.plot(history.history['loss'],     label='Entrenamiento')
ax2.plot(history.history['val_loss'], label='Validación')
ax2.set_title('Pérdida por Epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Pérdida')
ax2.legend()

plt.suptitle("Historial de Entrenamiento - CNN Siguelíneas", fontsize=13)
plt.tight_layout()
historial_path = os.path.join(IMAGES_DIR, 'historial_entrenamiento.png')
plt.savefig(historial_path, dpi=150, bbox_inches='tight')
print(f"Imagen guardada en: {historial_path}")
plt.show()

# -----------------------------------------------------------------------------
# 10. EXPORTACIÓN A TFLITE (para despliegue en servidor embebido)
# -----------------------------------------------------------------------------
# El modelo entrenado se convierte a TensorFlow Lite (.tflite) para reducir
# su tamaño y acelerar la inferencia en el servidor (Raspberry Pi, PC, etc.)
# que recibe las imágenes enviadas por el ESP32.

print("\nExportando modelo a TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(probability_model)
tflite_model = converter.convert()

tflite_path = 'modelo_siguelineas.tflite'
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

size_kb = os.path.getsize(tflite_path) / 1024
print(f"Modelo guardado en: {tflite_path}  ({size_kb:.1f} KB)")
print("\n¡Listo! El archivo .tflite puede cargarse en el servidor que")
print("recibe las imágenes del ESP32 para realizar la inferencia en tiempo real.")
