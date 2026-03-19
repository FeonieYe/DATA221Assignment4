# Q6
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist


(X_train_full, y_train_full), (X_test, y_test) = fashion_mnist.load_data()

X_train_full = X_train_full.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

X_train_full = X_train_full.reshape((-1, 28, 28, 1))
X_test = X_test.reshape((-1, 28, 28, 1))


model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(X_train_full, y_train_full, epochs=15, validation_split=0.1)


test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"CNN Test Accuracy: {test_acc:.4f}")

# Q6 Discussion:

# 1. For image data, CNNs generally outperform fully connected networks.
# This is because they are able to capture spatial hierarchy and local patterns. Unlike fully connected
# layers, which treat pixels as independent inputs,
# CNNs use filters to identify shapes, edges, and textures regardless of their location in the image,
# thus significantly reducing the number of parameters.

# 2. In this specific task, convolutional layers are learning basic visual features of clothing,
# such as the vertical edges of pants, the round neckline of a T-shirt, or the sharp edges and textures of sneakers.

# !This discussion section uses Gemini to help refine syntax and expression.!

# Q7
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

cm_cnn = confusion_matrix(y_test, y_pred)
print("Confusion Matrix - CNN:")
print(cm_cnn)

misclassified_indices = np.where(y_pred != y_test)[0]

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

plt.figure(figsize=(12, 4))
for i, index in enumerate(misclassified_indices[:3]):
    plt.subplot(1, 3, i + 1)
    plt.imshow(X_test[index].reshape(28, 28), cmap='gray')
    true_label = class_names[y_test[index]]
    pred_label = class_names[y_pred[index]]
    plt.title(f"True: {true_label}\nPred: {pred_label}")
    plt.axis('off')
plt.tight_layout()
plt.show()

# Q7 Discussion:

# 1. One pattern I've observed in misclassification is that the model often
# confuses items with similar outlines. For example, it might have difficulty
# distinguishing between "shirt," "T-shirt," and "sweatshirt," or different
# types of footwear like "sandals" and "sneakers,"because their basic shapes and
# pixel patterns are very similar at low resolution.

# 2. A practical way to improve CNN performance is to use data augmentation.
# which is by randomly rotating, flipping, or scaling training images,
# we can provide the model with more diverse samples,
# helping it learn more robust features and reducing
# the risk of overfitting observed in the training logs.

# !This discussion section also uses Gemini to help refine syntax and expression.!