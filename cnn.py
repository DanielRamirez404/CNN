import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import numpy as np
import matplotlib.pyplot as plt
import random

# extraer dataset
fashion_mnist = tf.keras.datasets.fashion_mnist

# categorías de ropa
class_names = ['Camiseta', 'Pantalones', 'Suéter', 'Vestido', 'Abrigo',
               'Sandalia', 'Blusa', 'Deportivos', 'Cartera', 'Botas']

# cargar la data
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# normalizar valores de píxeles entre 0 y 1
train_images = train_images / 255.0
test_images = test_images / 255.0

# crear el modelo
model = models.Sequential()

# añadir filtros (como se explicó en clase)
input_shape = (28, 28, 1) # (width, height, color_channels)
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape)) # aplica 32 filtros/detectores en 3x3 píxeles
model.add(layers.MaxPooling2D((2, 2))) # divide la resolución a la mitad
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))

# crear capa de output
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(len(class_names)))

print("Capas del Modelo: \n")
model.summary()
 
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

epochs = 10

print()
print(f"Entrenando {epochs} Epochs...")
history = model.fit(train_images, train_labels, epochs=epochs, 
                    validation_data=(test_images, test_labels))

print()
print(f"Evaluando el Modelo...")

test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)

print()
print(f"Precisión del Modelo Utilizando las Imágenes de Prueba: {round(test_acc, 4)}\n")

print("Creando Modelo de Probabilidad...")
probability_model = tf.keras.Sequential([model, 
                                         tf.keras.layers.Softmax()])

print("Generando Predicciones...")
predictions = probability_model.predict(test_images)

random_indexes = []

total_images = 25

for i in range(total_images):
  random_image_index = random.randint(0, len(test_images) - 1)
  random_indexes.append(random_image_index)

plt.figure(figsize=(10,10))

guess_count = 0

for i, image_index in enumerate(random_indexes):
  prediction = class_names[np.argmax(predictions[image_index])]
  real_class = class_names[test_labels[image_index]]
  
  if prediction == real_class:
    guess_count += 1

  plt.subplot(5,5,i+1)
  plt.xticks([])
  plt.yticks([])
  plt.grid(False)

  plt.imshow(test_images[image_index], cmap=plt.cm.binary)
  plt.xlabel(f"Pred: {prediction}\nReal: {real_class}")

print()
print(f"{guess_count}/{total_images} Resultados Correctos")
print()

plt.subplots_adjust(hspace=0.5)
plt.show()
