# Troubleshooting

Common issues and their solutions when working with Gaussian Processes.

## Numerical Instability

**Error**: `NumericalInstabilityError` or Cholesky decomposition failures.

**Cause**: The covariance matrix is not positive definite, often due to floating-point errors, duplicate data points, or extreme hyperparameter values.

**Solutions**:

1.  **Increase Jitter**: Add a small value to the diagonal.
    ```python
    gp = GaussianProcess(jitter=1e-5)  # Default is 1e-6
    ```
2.  **Increase Noise**: A higher observation noise can stabilize the matrix.
    ```python
    gp = GaussianProcess(noise_scale=0.1)
    ```
3.  **Check Data**: Ensure there are no duplicate `X` values (collisions). If duplicates exist, average their `y` values or add a very small perturbation to `X`.
4.  **Data Scaling**: Ensure inputs `X` and targets `y` are standardized (mean 0, variance 1).

## Poor Predictions

**Problem**: The model fits the training data poorly or generalizes badly.

**Solutions**:

1.  **Normalization**: Always normalize your inputs and outputs. GPs are sensitive to scale.
    ```python
    X_mean, X_std = X.mean(), X.std()
    X_norm = (X - X_mean) / X_std
    ```
2.  **Kernel Selection**: The RBF kernel assumes smoothness. If your function is rough, try the `MaternKernel`. If it has a trend, consider adding a `PolynomialKernel` or modeling the mean function explicitly.
3.  **Local Minima**: The optimizer might be stuck in a local minimum. Try restarting training with different random initializations of the hyperparameters.
4.  **More Training**: Increase the number of epochs or the learning rate.

## Slow Training

**Problem**: Training is too slow.

**Solutions**:

1.  **GPU**: Use a GPU.
2.  **Data Size**: Standard GPs scale as $O(N^3)$. If $N > 2000-5000$, standard GPs become intractable. You may need to downsample your data or use sparse GP approximations (not yet implemented in this version of GPNN).
3.  **Inference Mode**: Ensure you wrap prediction code in `torch.no_grad()` to avoid building computation graphs during inference.
