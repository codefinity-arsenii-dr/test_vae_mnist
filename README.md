# testVAE - VAE MNIST Testing Library

A comprehensive testing library for Variational Autoencoder (VAE) projects on the MNIST dataset.

## Overview

This library provides utility functions and test modules to help validate and test VAE implementations for MNIST digit generation and reconstruction tasks.

## Installation

### From source

```bash
git clone <repository-url>
cd test_vae_mnist
pip install -e .
```

### Using pip

```bash
pip install -r requirements.txt
```

## Structure

```
test_vae_mnist/
├── testVAE/
│   ├── test/
│   │   ├── __init__.py
│   │   ├── task1.py
│   │   ├── task2.py
│   │   ├── task3.py
│   │   └── task4.py
│   ├── __init__.py
│   └── utils.py
├── README.md
├── requirements.txt
└── setup.py
```

## Features

### Utility Functions

The `testVAE.utils` module provides helpful functions for Jupyter notebook environments:

- **`display_hint(text: str)`**: Display formatted hint text in markdown
- **`display_solution(code: str)`**: Display syntax-highlighted Python code solutions
- **`display_check(correct: bool, text: str)`**: Display colored feedback (green for correct, red for incorrect)
- **`np_random_generator(fixed_rng: bool)`**: Create numpy random generators with optional fixed seed

### Test Modules

The library includes four test task modules:
- `task1.py` - Task 1 tests
- `task2.py` - Task 2 tests
- `task3.py` - Task 3 tests
- `task4.py` - Task 4 tests

## Usage

```python
from testVAE.utils import display_hint, display_solution, display_check, np_random_generator

# Display a hint
display_hint("**Tip**: Remember to normalize your input data")

# Display a solution
solution_code = """
def encoder(x):
    return model.encode(x)
"""
display_solution(solution_code)

# Display check results
display_check(True, "✓ Test passed!")
display_check(False, "✗ Test failed - expected shape (28, 28)")

# Create random generator
rng = np_random_generator(fixed_rng=True)  # Fixed seed for reproducibility
data = rng.random((100, 784))
```

## Requirements

- Python >= 3.7
- numpy >= 1.20.0
- ipython >= 7.0.0
- pygments >= 2.10.0

## Development

To contribute or modify the library:

1. Clone the repository
2. Install in development mode: `pip install -e .`
3. Make your changes
4. Run tests (when available)

## License

This project is licensed under the MIT License.

## Contact

For questions or issues, please open an issue on the GitHub repository.

