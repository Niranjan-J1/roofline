# Reference data scripts

Each file in `tests/fixtures` holds a model's public `config.json` and a parameter
count worked out from its weight-file headers. The tests check roofline's formulas
against that count. These scripts need a network connection; the tests don't.

From the repo root, with roofline installed:

```bash
python scripts/read_headers.py headers.json mistralai/Mistral-7B-v0.1
python scripts/make_fixtures.py headers.json tests/fixtures mistralai/Mistral-7B-v0.1
pytest
```

Pass several repo names to do more than one at a time. `headers.json` is a temporary
file; don't commit it.

## Adding a model family

1. Look through the tensor names and shapes in `headers.json`. Decide which tensors
   are learned parameters. `make_fixtures.py` only has rules for files seen so far, so
   buffers, packed data or duplicate weights may need a new rule.
2. Build the fixture and run `pytest`. The total must be within 0.1%.
3. If it isn't, work out why before changing a formula. Don't loosen the tolerance.
4. Add the `model_type` to the checked families in `src/roofline/config.py`.

`tests/fixtures/unsupported` holds configs for layouts roofline refuses to count.
Those contain only a repo name and its config.

The configs belong to their model repos. Check a repo's license before adding one.
