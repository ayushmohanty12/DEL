import numpy as np
import matplotlib.pyplot as plt

# A) Basic neuron
class Neuron:
    def __init__(self, input_size):
        self.weights = np.random.rand(input_size)
        self.bias = np.random.rand()

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward(self, inputs):
        weighted_sum = np.dot(inputs, self.weights) + self.bias
        output = self.sigmoid(weighted_sum)
        return output


input_size = 5
num_samples = 100
inputs = np.random.rand(num_samples, input_size)

neuron = Neuron(input_size)

outputs = np.zeros(num_samples)
for i in range(num_samples):
    outputs[i] = neuron.forward(inputs[i, :])

print(outputs)

x_values = np.linspace(-10, 10, 100)
sigmoid_values = neuron.sigmoid(x_values)

plt.figure(figsize=(8, 6))
plt.plot(x_values, sigmoid_values, label='Sigmoid Activation Function')
plt.title('Sigmoid Activation Function')
plt.xlabel('Input')
plt.ylabel('Output')
plt.legend()
plt.grid(True)
plt.show()


# B) Activation functions
plt.figure(figsize=(8, 5))

def sig(x):
    return 1 / (1 + np.exp(-x))


x = np.linspace(-10, 10, 50)
p = sig(x)

plt.xlabel("x")
plt.ylabel("Sigmoid(x)")
plt.title('Sigmoid Function')
plt.plot(x, p)
plt.show()


def HyperbolicTan(t):
    return np.tanh(t)


t = np.linspace(-5, 5, 1000)
plt.plot(t, HyperbolicTan(t))
plt.title('Hyperbolic Tan Activation Function')
plt.show()


def RectifiedLinearUnit(t):
    lst = []
    for i in t:
        if i >= 0:
            lst.append(i)
        else:
            lst.append(0)
    return lst


arr = np.linspace(-5, 5)
plt.plot(arr, RectifiedLinearUnit(arr))
plt.title('Rectified Linear Unit Activation Function')
plt.show()


def softmax(t):
    return np.exp(t) / np.sum(np.exp(t))


t = np.linspace(-5, 5, 200)
plt.plot(t, softmax(t))
plt.title("Softmax Activation Function")
plt.show()
