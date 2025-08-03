import tensorflow as tf


# 🔹 Load MNIST dataset (built into TensorFlow)
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# 🔹 Normalize pixel values (0–255 → 0–1)
X_train = X_train / 255.0
X_test = X_test / 255.0

# 🔹 One-hot encode labels
y_train =tf.keras.utils. to_categorical(y_train, 10)
y_test =tf.keras.utils. to_categorical(y_test, 10)

# ✅ Build MLP model (no CNN)
model = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),       # convert 2D image to 1D vector
    tf.keras.layers.Dense(128, activation='relu'),       # hidden layer 1
    tf.keras.layers.Dense(64, activation='relu'),        # hidden layer 2
    tf.keras.layers.Dense(10, activation='softmax')      # output layer (10 classes)
])

# 🔧 Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 🏋️ Train the model
model.fit(X_train, y_train, epochs=10, batch_size=128, validation_data=(X_test, y_test))

# ✅ Evaluate performance
loss, acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {acc:.4f}")

# 🔮 Predict a single digit
import numpy as np
sample = np.expand_dims(X_test[99], axis=0)  # shape (1, 28, 28)
prediction = model.predict(sample)
predicted_class = np.argmax(prediction, axis=1)
print(f"\n🖊️ Predicted digit: {predicted_class}")