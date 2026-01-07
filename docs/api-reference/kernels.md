# Kernels

All kernels inherit from the base `Kernel` class and implement the covariance function.

## RBFKernel (Radial Basis Function)

Also known as the Squared Exponential kernel. It produces smooth, infinitely differentiable functions. Best for modeling smooth phenomena.

**Mathematical form**:
$$ k(x, x') = \sigma^2 \exp\left(-\frac{||x - x'||^2}{2\ell^2}\right) $$

**Usage**:

```python
from gpnn import RBFKernel

kernel = RBFKernel(
    length_scale=1.0,  # Controls how quickly correlation decays with distance
    amplitude=1.0       # Controls vertical scale of variation
)
```

**Parameters**:

*   `length_scale` (float): Characteristic length scale ($\ell$). Larger values mean functions vary more slowly.
*   `amplitude` (float): Signal variance ($\sigma^2$). Scaling factor for the kernel.

**Use cases**: Smooth functions, interpolation, general-purpose regression.

## MaternKernel

More flexible than RBF, allows control over smoothness. The implementation currently uses $\nu=3/2$ (once differentiable).

**Mathematical form** ($\nu=3/2$):
$$ k(x, x') = \sigma^2 \left(1 + \frac{\sqrt{3}r}{\ell}\right) \exp\left(-\frac{\sqrt{3}r}{\ell}\right) $$
where $r = ||x - x'||$.

**Usage**:

```python
from gpnn import MaternKernel

kernel = MaternKernel(
    length_scale=1.0,   # Controls decay rate
    amplitude=1.0       # Controls vertical scale
)
```

**Parameters**:

*   `length_scale` (float): Characteristic length scale ($\ell$).
*   `amplitude` (float): Signal variance ($\sigma^2$).

**Use cases**: Rougher functions, time series, signals with discontinuities or rapid changes.

## PolynomialKernel

Non-stationary kernel for polynomial trends.

**Mathematical form**:
$$ k(x, x') = (\alpha + x \cdot x')^d $$

**Usage**:

```python
from gpnn import PolynomialKernel

kernel = PolynomialKernel(
    degree=2,   # Polynomial degree (1=linear, 2=quadratic, etc.)
    alpha=1.0   # Offset term
)
```

**Parameters**:

*   `degree` (int): The degree of the polynomial ($d$).
*   `alpha` (float): Offset parameter ($\alpha$).

**Use cases**: Polynomial trends, global trends, non-stationary patterns.
