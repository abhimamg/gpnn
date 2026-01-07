# GPNN - Gaussian Process Neural Networks

A Python package for Gaussian Process (GP) regression with PyTorch, featuring various kernel implementations, uncertainty quantification, and automatic hyperparameter optimization through gradient descent.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

- **Multiple Kernels**: RBF (Squared Exponential), Matérn, and Polynomial kernels
- **Automatic Differentiation**: PyTorch-based implementation with learnable hyperparameters
- **GPU Support**: Full PyTorch GPU acceleration for large-scale problems
- **Uncertainty Quantification**: Built-in prediction uncertainty estimates with confidence intervals
- **Robust Numerics**: Automatic jitter adjustment for numerical stability
- **Visualization**: Publication-quality plotting of predictions with uncertainty
- **Modular Design**: Clean, extensible architecture with custom exceptions and configuration

## Installation

### From PyPI (when published)

```bash
pip install gpnn
```

### From Source

```bash
git clone https://github.com/abhimamg/gpnn.git
cd gpnn
pip install .
```

### Development Installation

For development with all dependencies:

```bash
git clone https://github.com/abhimamg/gpnn.git
cd gpnn
uv sync
```

## Requirements

- Python 3.12+
- PyTorch 2.0+
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- Matplotlib >= 3.5.0

## Citation

If you use GPNN in your research, please cite:

```bibtex
@software{gpnn2025,
  author = {Mamgain, Abhishek},
  title = {GPNN: Gaussian Process Neural Networks with PyTorch},
  year = {2025},
  url = {https://github.com/abhimamg/gpnn}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [PyTorch](https://pytorch.org/)
- Inspired by [GPyTorch](https://gpytorch.ai/) and [scikit-learn](https://scikit-learn.org/)
- Mathematical foundations from "Gaussian Processes for Machine Learning" by Rasmussen & Williams

## Contact

- **Author**: Abhishek Mamgain
- **Email**: abhi.mamg@gmail.com
- **GitHub**: [@abhimamg](https://github.com/abhimamg)
