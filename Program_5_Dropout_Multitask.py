import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# A) Dropout and Gradient Clipping

# Generate synthetic dataset
X, y = make_classification(
    n_samples=1000, n_features=20, n_classes=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Define a neural network model with dropout
def create_dropout_model(dropout_rate=0.2):
    model = Sequential([
        Dense(64, input_shape=(X_train.shape[1],), activation='relu'),
        Dropout(dropout_rate),
        Dense(32, activation='relu'),
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid')
    ])
    return model


# Compile model with Adam optimizer and binary crossentropy loss
dropout_model = create_dropout_model(dropout_rate=0.2)
dropout_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train model with dropout
dropout_history = dropout_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=0
)


# Define a neural network model with gradient clipping
def create_gradient_clip_model(clip_norm=1.0):
    model = Sequential([
        Dense(64, input_shape=(X_train.shape[1],), activation='relu'),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    optimizer = Adam(clipnorm=clip_norm)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


# Train model with gradient clipping
gradient_clip_model = create_gradient_clip_model(clip_norm=1.0)
gradient_clip_history = gradient_clip_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=0
)

# Plot training history for models with dropout and gradient clipping
plt.figure(figsize=(10, 6))
plt.plot(
    dropout_history.history['accuracy'],
    label='Dropout Training Accuracy',
    linestyle='--'
)
plt.plot(
    dropout_history.history['val_accuracy'],
    label='Dropout Validation Accuracy'
)
plt.plot(
    gradient_clip_history.history['accuracy'],
    label='Gradient Clip Training Accuracy',
    linestyle='--'
)
plt.plot(
    gradient_clip_history.history['val_accuracy'],
    label='Gradient Clip Validation Accuracy'
)
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()


# B) Multitasking and Early Stopping
from tensorflow import keras
from tensorflow.keras import layers

mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train, x_test = x_train / 255.0, x_test / 255.0

y_train_parity = np.array([
    np.sum(np.array(list(map(int, str(y))))) % 2 for y in y_train
])
y_test_parity = np.array([
    np.sum(np.array(list(map(int, str(y))))) % 2 for y in y_test
])

# Display a few images from the dataset
plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(x_train[i], cmap=plt.cm.binary)
    plt.xlabel(y_train[i])
plt.show()

inputs = keras.Input(shape=(28, 28))
x = layers.Flatten()(inputs)
x = layers.Dense(128, activation='relu')(x)
outputs = layers.Dense(10, activation='softmax')(x)
outputs_parity = layers.Dense(1, activation='sigmoid')(x)

model = keras.Model(inputs=inputs, outputs=[outputs, outputs_parity])

model.compile(
    optimizer='adam',
    loss=['sparse_categorical_crossentropy', 'binary_crossentropy'],
    metrics=[['accuracy'], ['accuracy']]
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    x_train, [y_train, y_train_parity],
    epochs=20,
    validation_split=0.2,
    callbacks=[early_stopping]
)

early_stopping_epoch = np.argmin(history.history['val_loss']) + 1
print("\n\nEarly stopping occurred at epoch:", early_stopping_epoch)

# Plotting the training and validation loss
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.axvline(
    x=early_stopping_epoch,
    color='r',
    linestyle='--',
    label='Early Stopping'
)
plt.legend()
plt.show()
