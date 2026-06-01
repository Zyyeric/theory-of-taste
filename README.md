# Theory of Taste

## Environment

Use `uv` for dependency management:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m playwright install chromium
```

Create a local env file from the example:

```bash
cp env/.env.example env/.env
```

Then edit `env/.env` and set:

```bash
OPENAI_API_KEY=your-new-openai-api-key
THEORY_OF_TASTE_ORCHESTRATOR_MODEL=gpt-5.4-mini
THEORY_OF_TASTE_CHEF_MODEL=gpt-5.4-mini
```

Do not commit `env/.env`; it is intentionally ignored by git.

## Run E2E

```bash
python scripts/run_e2e.py
```

Or pass a custom payload:

```bash
python scripts/run_e2e.py --payload '{"zipcode":"60614","budget":40,"time":"45 minutes","servings":4,"number_of_dishes":2,"cuisine":"Italian","available_items":["pasta","olive oil","garlic"]}'
```

The runner logs workflow progress to the console. Use `--log-level DEBUG` when you need to see lower-level Whole Foods and FlavorDB request details:

```bash
python scripts/run_e2e.py --log-level DEBUG --payload '{"zipcode":"60614","budget":40,"time":"45 minutes","servings":4,"number_of_dishes":2,"cuisine":"Japanese, Mexican","available_items":["rice","soy sauce","eggs","butter"]}'
```

## Tests

The package uses a `src/` layout. Run tests with:

```bash
PYTHONPATH=src python -m unittest
```
