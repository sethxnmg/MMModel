# MMModel training gym

A local, auditable Hugging Face model-training gym for supportive, evidence-aware team reasoning.

## First local run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
mmgym demo
```

This creates a SQLite run ledger and a reference run. The initial implementation is an engineering scaffold, not a trained or safety-certified model.
