# Quick Start Guide

This guide will walk you through a basic example of using GPNN for Gaussian Process regression.

## Basic Example

Here is a complete example of how to generate synthetic data, train a GP model, and visualize the results.

### 1. Import Dependencies

```python
import torch
import numpy as np
import random
from gpnn import GaussianProcess, RBFKernel, plot_gp_predictions
```

### 2. Setup and Data Generation

Set random seeds for reproducibility and generate synthetic data.

```python
# Set seeds for reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Generate synthetic data
N = 100
X_full = torch.randn(N, 1)
y_full = torch.sin(X_full * 2.0 * np.pi / 4.0) + torch.randn(N, 1) * 0.1

# Split data
train_size = 80
X_train = X_full[:train_size]
y_train = y_full[:train_size]
X_val = X_full[train_size:]
y_val = y_full[train_size:]
```

### 3. Initialize Model

Initialize the Gaussian Process model with an RBF kernel.

```python
# Initialize GP model with RBF kernel
kernel = RBFKernel(length_scale=1.0, amplitude=1.0)
gp_model = GaussianProcess(kernel=kernel, noise_scale=0.1)
```

### 4. Train the Model

Optimize the hyperparameters using gradient descent.

```python
# Train the model (optimize hyperparameters)
optimizer = torch.optim.Adam(gp_model.parameters(), lr=0.05)
epochs = 30

for epoch in range(epochs):
    nll = gp_model.train_step(X_train, y_train, optimizer)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}, NLL = {nll:.4f}")
```

### 5. Make Predictions

Generate predictions on a test grid.

```python
# Make predictions on a grid
grid = torch.linspace(-3, 3, 100).unsqueeze(1)
mu, var = gp_model.predict(grid)
```

### 6. Visualize Results

Plot the training data, predictions, and uncertainty intervals.

```python
# Visualize results
plot_gp_predictions(X_train, y_train, grid, mu, var,
                   title="GP Regression with RBF Kernel")
```

### 7. Inspect Hyperparameters

View the learned hyperparameters.

```python
# Inspect learned hyperparameters
print(f"\nLearned hyperparameters:")
print(gp_model.get_hyperparameters())
```

## Running the Example

You can run the full example script provided in the `examples/` directory:

```bash
python examples/basic_example.py
```
