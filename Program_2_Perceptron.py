import numpy as np

class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        # Initialize weights and bias
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0

        for epoch in range(self.epochs):
            for i in range(X.shape[0]):
                # Compute the weighted sum and apply the step function
                prediction = self.predict(X[i])
                error = y[i] - prediction

                # Update weights and bias
                self.weights += self.learning_rate * error * X[i]
                self.bias += self.learning_rate * error

    def predict(self, x):
        # Compute the weighted sum
        weighted_sum = np.dot(x, self.weights) + self.bias

        # Apply the step function
        return 1 if weighted_sum >= 0 else 0


# Example usage
# Assuming you have X_train and y_train for training
X_train = np.array([[2, 3], [1, 4], [3, 5], [4, 2]])
y_train = np.array([0, 0, 1, 1])

# Create and train the perceptron
perceptron = Perceptron(learning_rate=0.01, epochs=100)
perceptron.fit(X_train, y_train)

# Predict a new data point
new_data_point = np.array([2, 4])
prediction = perceptron.predict(new_data_point)
print(f"Prediction for {new_data_point}: {prediction}")
