# Development

## Contributing

Contributions are welcome! Please follow these steps:

1.  Fork the repository.
2.  Create a feature branch (`git checkout -b feature/amazing-feature`).
3.  Make your changes.
4.  Add tests for new functionality.
5.  Ensure all tests pass.
6.  Commit your changes (`git commit -m 'Add amazing feature'`).
7.  Push to the branch (`git push origin feature/amazing-feature`).
8.  Open a Pull Request.

Please see `CONTRIBUTING.md` for detailed guidelines.

## Running Tests

We use `pytest` for testing.

```bash
pytest tests/
```

To run a specific test file:

```bash
pytest tests/test_kernels.py
```

## Code Quality

We use `ruff` for linting and formatting.

```bash
# Format code
ruff format .

# Lint code
ruff check .
```

## Building Documentation

To build and preview the documentation locally (requires `mkdocs` and `mkdocs-material`):

```bash
pip install mkdocs mkdocs-material
mkdocs serve
```

The documentation will be available at `http://127.0.0.1:8000`.
