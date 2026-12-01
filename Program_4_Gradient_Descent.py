from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD
import matplotlib.pyplot as plt

# Load Iris dataset
iris_data = load_iris()
X = iris_data.data
y = iris_data.target

# One-hot encode target variable
onehot_encoder = OneHotEncoder(sparse_output=False)
y_onehot = onehot_encoder.fit_transform(y.reshape(-1, 1))

# Split dataset into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42
)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Define simple neural network model
def create_model():
    model = Sequential([
        Dense(64, input_shape=(X_train_scaled.shape[1],), activation='relu'),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])
    return model


# Compile model with Gradient Descent optimizer
gd_optimizer = SGD(learning_rate=0.01)
gd_model = create_model()
gd_model.compile(
    optimizer=gd_optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Fit the model with Gradient Descent
gd_history = gd_model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test_scaled, y_test),
    verbose=0
)

# Compile model with Stochastic Gradient Descent optimizer
sgd_optimizer = SGD(learning_rate=0.01)
sgd_model = create_model()
sgd_model.compile(
    optimizer=sgd_optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Fit the model with Stochastic Gradient Descent
sgd_history = sgd_model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=1,
    validation_data=(X_test_scaled, y_test),
    verbose=0
)

# Plot training history for Gradient Descent
plt.figure(figsize=(10, 6))
plt.plot(gd_history.history['loss'], label='Train Loss (GD)')
plt.plot(gd_history.history['val_loss'], label='Validation Loss (GD)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss (GD)')
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(gd_history.history['accuracy'], label='Train Accuracy (GD)')
plt.plot(gd_history.history['val_accuracy'], label='Validation Accuracy (GD)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy (GD)')
plt.show()

# Plot training history for Stochastic Gradient Descent
plt.figure(figsize=(10, 6))
plt.plot(sgd_history.history['loss'], label='Train Loss (SGD)')
plt.plot(sgd_history.history['val_loss'], label='Validation Loss (SGD)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss (SGD)')
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(sgd_history.history['accuracy'], label='Train Accuracy (SGD)')
plt.plot(sgd_history.history['val_accuracy'], label='Validation Accuracy (SGD)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy (SGD)')
plt.show()
