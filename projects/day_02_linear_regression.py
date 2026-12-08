"""A small linear regression example trained with gradient descent."""

import numpy as np
import matplotlib.pyplot as plt


# Training data: study hours are the input (X), and marks are the target (Y).
X = np.array([1, 2, 3, 4, 5], dtype=float)
Y = np.array([20, 30, 40, 50, 60], dtype=float)

# Start with a flat line: weight and bias both begin at zero.
weight = 0.0
bias = 0.0

# These settings control how quickly and how long gradient descent learns.
learning_rate = 0.01
iterations = 2000
cost_history = []


def predict(x, current_weight, current_bias):
    """Calculate predictions using y_pred = weight * X + bias."""
    return current_weight * x + current_bias


def mean_squared_error(actual, predicted):
    """Return the average squared difference between actual and predicted values."""
    return np.mean((predicted - actual) ** 2)


# Record the cost before training so we can compare it with the final cost.
initial_cost = mean_squared_error(Y, predict(X, weight, bias))

# Gradient descent repeatedly nudges weight and bias to reduce the prediction error.
number_of_examples = len(X)
for _ in range(iterations):
    # Find the current predictions and their errors.
    predictions = predict(X, weight, bias)
    errors = predictions - Y

    # Compute the gradients: the direction and size of each parameter's error.
    weight_gradient = (2 / number_of_examples) * np.sum(errors * X)
    bias_gradient = (2 / number_of_examples) * np.sum(errors)

    # Update both parameters in the direction that reduces the cost.
    weight -= learning_rate * weight_gradient
    bias -= learning_rate * bias_gradient

    # Keep this iteration's cost so it can be plotted later.
    cost_history.append(mean_squared_error(Y, predict(X, weight, bias)))

# Predict marks for a student who studies for six hours.
six_hour_prediction = predict(6.0, weight, bias)
final_cost = cost_history[-1]

# Print the starting and learned results in a readable format.
print(f"Initial cost (MSE): {initial_cost:.4f}")
print(f"Final cost (MSE): {final_cost:.4f}")
print(f"Learned weight: {weight:.4f}")
print(f"Learned bias: {bias:.4f}")
print(f"Predicted marks for 6 study hours: {six_hour_prediction:.2f}")

# Draw the original training points together with the learned regression line.
line_x = np.linspace(X.min(), X.max(), 100)
line_y = predict(line_x, weight, bias)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(X, Y, color="blue", label="Training data")
plt.plot(line_x, line_y, color="red", label="Fitted regression line")
plt.xlabel("Study hours")
plt.ylabel("Student marks")
plt.title("Study Hours and Marks")
plt.legend()

# Draw how the MSE cost decreases over the training iterations.
plt.subplot(1, 2, 2)
plt.plot(range(1, iterations + 1), cost_history, color="green")
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("Cost During Gradient Descent")
plt.tight_layout()
plt.show()
