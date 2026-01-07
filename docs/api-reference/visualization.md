# Visualization Functions

Helper functions for visualizing GP predictions and training progress.

## plot_gp_predictions

Plot predictions with uncertainty for 1D inputs.

```python
from gpnn import plot_gp_predictions

plot_gp_predictions(
    X_train, y_train,    # Training data
    X_test, mean, var,   # Predictions
    title="GP Regression",
    confidence_level=0.95,  # 95% confidence intervals
    figsize=(10, 6),
    save_path='results.png'  # Optional: save to file
)
```

**Arguments**:

*   `X_train` (Tensor/ndarray): Training inputs.
*   `y_train` (Tensor/ndarray): Training targets.
*   `X_test` (Tensor/ndarray): Test/grid inputs.
*   `mean` (Tensor/ndarray): Predictive mean.
*   `var` (Tensor/ndarray): Predictive variance.
*   `title` (str): Plot title.
*   `confidence_level` (float): Confidence level for the shaded region (default: 0.95).
*   `figsize` (tuple): Figure size (width, height).
*   `save_path` (str, optional): Path to save the plot image.

## plot_training_metrics

Plot training loss over epochs.

```python
from gpnn import plot_training_metrics

losses = [0.5, 0.4, 0.35, ...]
plot_training_metrics(losses, title="Training Loss")
```

**Arguments**:

*   `losses` (list): List of loss values.
*   `title` (str): Plot title.
*   `figsize` (tuple): Figure size.
*   `save_path` (str, optional): Path to save the plot image.
