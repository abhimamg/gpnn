# Advanced Usage

This section covers advanced topics such as GPU acceleration, model comparison, and custom training loops.

## GPU Acceleration

GPNN is built on PyTorch, allowing seamless GPU acceleration. This is crucial for larger datasets (N > 1000) as GP inference scales as $O(N^3)$.

```python
import torch
from gpnn import GaussianProcess, RBFKernel

# Check for CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Move model to GPU
gp = GaussianProcess(kernel=RBFKernel()).to(device)

# Move data to GPU
X_train = X_train.to(device)
y_train = y_train.to(device)

# Training works the same way
gp.fit(X_train, y_train)

# For prediction, ensure test inputs are also on the device
mean, var = gp.predict(X_test.to(device))
```

## Comparing Multiple Kernels

Different kernels encode different prior assumptions about the function. You can train multiple models and compare them using validation error or log-likelihood.

See `examples/advanced_example.py` for a full implementation.

```python
# Initialize models with different kernels
models = {
    'RBF': GaussianProcess(kernel=RBFKernel()),
    'Matérn': GaussianProcess(kernel=MaternKernel()),
    'Polynomial': GaussianProcess(kernel=PolynomialKernel(degree=2))
}

# Train each model and compare validation MSE
for name, gp in models.items():
    # Train ...
    # Evaluate ...
    print(f"{name} MSE: {mse}")
```

## Custom Optimization

You can customize the optimization process, for example, by using different learning rates for different parameters.

```python
# Different learning rates for kernel and noise
optimizer = torch.optim.Adam([
    {'params': gp.kernel.parameters(), 'lr': 0.1},
    {'params': [gp.log_noise_scale], 'lr': 0.01}
])
```

## Hyperparameter Initialization

Starting with good hyperparameters can significantly improve convergence speed and avoid local optima.

```python
# Heuristic: Length scale related to input range/density
data_lengthscale = X_train.std()

# Heuristic: Amplitude related to output variance
data_std = y_train.std()

kernel = RBFKernel(
    length_scale=data_lengthscale.item(),
    amplitude=data_std.item()
)
gp = GaussianProcess(kernel=kernel, noise_scale=0.1 * data_std.item())
```

## Multiple Outputs

For multi-output regression (predicting multiple target variables), the standard approach is to train independent GPs for each output dimension.

```python
# X shape: (N, D), Y shape: (N, K)
n_outputs = y_train.shape[1]
gps = [GaussianProcess(kernel=RBFKernel()) for _ in range(n_outputs)]

for i, gp in enumerate(gps):
    gp.fit(X_train, y_train[:, i:i+1])
```
