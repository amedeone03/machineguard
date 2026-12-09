# Contributing

Use the [local setup](README.md#local-setup) to create the Python 3.14 environment
and start dependencies when needed. Install the development tools with
`python -m pip install -e '.[dev]'`.

```bash
ruff check .
python -m pytest
```

For the PostgreSQL integration test, set `MACHINEGUARD_TEST_DATABASE_URL` to a
local test database. The test uses temporary tables.

Work on a focused branch and open a PR against `main`. Describe the change and
how you verified it. Keep raw datasets, environment files, and generated outputs
out of commits.
