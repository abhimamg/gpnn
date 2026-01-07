# GaussianProcess Model

The main class for GP regression.

## Initialization

```python
from gpnn import GaussianProcess

gp = GaussianProcess(
    kernel=None,         # Kernel object (defaults to RBFKernel)
    noise_scale=0.1,     # Observation noise (sigma)
    jitter=1e-6          # Numerical stability parameter
)
```

**Parameters**:

*   `kernel` (Kernel, optional): The covariance kernel instance. If None, uses `RBFKernel`.
*   `noise_scale` (float): Initial observation noise standard deviation ($\sigma_n$).
*   `jitter` (float): Small positive value added to the diagonal of the covariance matrix for numerical stability during Cholesky decomposition.

## Methods

### fit

Fit the GP to training data and compute marginal log-likelihood.

```python
def fit(self, X_train, y_train):
    ...
```

**Arguments**:

*   `X_train` (torch.Tensor): Training inputs of shape `(N, D)`.
*   `y_train` (torch.Tensor): Training targets of shape `(N, 1)`.

**Returns**:

*   `log_likelihood` (torch.Tensor): The negative marginal log-likelihood (for minimization).

### predict

Make predictions at test points with uncertainty.

```python
def predict(self, X_test, full_cov=False, return_std=False):
    ...
```

**Arguments**:

*   `X_test` (torch.Tensor): Test inputs of shape `(M, D)`.
*   `full_cov` (bool): If True, returns the full covariance matrix `(M, M)`. If False, returns the diagonal variance `(M, 1)`.
*   `return_std` (bool): If True, returns standard deviation instead of variance.

**Returns**:

*   `mean` (torch.Tensor): Predictive mean of shape `(M, 1)`.
*   `variance` (torch.Tensor): Predictive variance (or covariance or std) depending on flags.

### train_step

Perform one gradient descent step to optimize hyperparameters.

```python
def train_step(self, X_train, y_train, optimizer):
    ...
```

**Arguments**:

*   `X_train` (torch.Tensor): Training inputs.
*   `y_train` (torch.Tensor): Training targets.
*   `optimizer` (torch.optim.Optimizer): PyTorch optimizer.

**Returns**:

*   `loss` (float): The value of the negative log-likelihood loss for this step.

### get_hyperparameters

Get current hyperparameter values as a dictionary.

```python
def get_hyperparameters(self):
    ...
```

**Returns**:

*   `dict`: A dictionary containing values for noise scale, kernel parameters, etc.
