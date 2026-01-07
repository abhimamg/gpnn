# Mathematical Background

Gaussian Processes (GPs) are a powerful non-parametric Bayesian method for regression and classification.

## Definition

A Gaussian Process is a collection of random variables, any finite number of which have a joint Gaussian distribution. It is fully specified by its mean function $m(x)$ and covariance function $k(x, x')$.

$$ f(x) \sim \mathcal{GP}(m(x), k(x, x')) $$

Usually, we assume a zero mean function $m(x) = 0$ for simplicity, relying on the kernel to capture the structure.

## The Model

Given a dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$, we assume the relationship:

$$ y = f(x) + \varepsilon $$

where $\varepsilon \sim \mathcal{N}(0, \sigma_n^2)$ is Gaussian noise.

## Prediction

We want to predict the function value $f_*$ at a test point $x_*$. The joint distribution of the observed target values $y$ and the test target $f_*$ is:

$$
\begin{bmatrix} y \\ f_* \end{bmatrix} \sim \mathcal{N}\left( 0, \begin{bmatrix} K(X, X) + \sigma_n^2 I & K(X, x_*) \\ K(x_*, X) & K(x_*, x_*) \end{bmatrix} \right)
$$

By conditioning on the observed data $y$, we get the posterior predictive distribution for $f_*$:

$$ f_* | X, y, x_* \sim \mathcal{N}(\bar{f}_*, \mathbb{V}[f_*]) $$

where:

$$ \bar{f}_* = K(x_*, X) [K(X, X) + \sigma_n^2 I]^{-1} y $$

$$ \mathbb{V}[f_*] = K(x_*, x_*) - K(x_*, X) [K(X, X) + \sigma_n^2 I]^{-1} K(X, x_*) $$

## Hyperparameter Optimization

The kernel function $k(x, x')$ usually has parameters $\theta$ (e.g., length scale, amplitude). We estimate these by maximizing the marginal log-likelihood of the data:

$$ \log p(y|X, \theta) = -\frac{1}{2} y^\top [K_\theta + \sigma_n^2 I]^{-1} y - \frac{1}{2} \log |K_\theta + \sigma_n^2 I| - \frac{N}{2} \log 2\pi $$

In GPNN, we minimize the negative log-likelihood using PyTorch's automatic differentiation and gradient descent optimizers (like Adam).
