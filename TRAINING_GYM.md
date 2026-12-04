# MMModel Training Gym: Implementation Decisions

The initial gym is a local Python package using Hugging Face Transformers, Datasets, Accelerate-compatible Trainer APIs, PEFT/LoRA, and SQLite. It is an experimental training and evaluation scaffold, not a validated safety control or production multi-agent authority system.

## Decisions and operating defaults

- **Base model:** configurable Hugging Face model ID; begin with a small instruction-tuned causal model that fits available hardware. Verify its model card, license, tokenizer/chat template, provenance, and safety limitations before download or use. A model identifier is not an endorsement.
- **Training:** supervised fine-tuning with LoRA first. Default one epoch, learning rate `2e-4`, batch size 1 with gradient accumulation 8, max sequence length 1024. These are starting parameters only; tune against held-out results. DPO/preference optimization is deferred until preference data and a separate evaluation protocol exist.
- **Data:** UTF-8 JSON Lines. Each record must include `messages` ending with an assistant message and metadata `reviewed`, `license`, `source`, `category`, and `difficulty`. Training rejects records not explicitly marked human-reviewed. Do not include secrets, private conversations, personal data, or material without a documented legal basis and license.
- **Validation split:** reserve a disjoint, versioned holdout set before training. Do not use the training file as the sole evaluation set. This initial SFT command does not yet orchestrate holdout scoring; report metrics separately before checkpoint promotion.
- **Tracking:** SQLite is a local ledger for tasks, runs, candidates, evaluations, checkpoints, and audit events. Keep the DB on encrypted local storage with restricted access; it is not an immutable or multi-user audit service.
- **Rubric:** weighted screening rubric in `src/mmmodel/evaluation.py`. Current deterministic checks only catch a few literal patterns; neutral defaults are unknown, not evidence of quality. All candidate outputs are marked for human review. Never use the baseline score as the sole deployment or people-impact decision.
- **Sandbox:** `src/mmmodel/sandbox.py` invokes Docker using argv (no shell), disabled network, read-only root and workspace, dropped capabilities, no-new-privileges, PID/memory/CPU limits, timeout, and a digest-pinned image requirement. Use a disposable unprivileged worker and a hardened container runtime. Docker isolation is not a perfect security boundary; do not mount secrets, the Docker socket, home directories, or production data. For hostile code, prefer a dedicated microVM/sandbox service.
- **Promotion:** checkpoints remain experimental. There is no automatic production promotion. Require independent holdout evaluation, human review, license/privacy review, and explicit operator approval.
- **Retention/access:** no remote telemetry by default. Restrict access to datasets, prompts, outputs, and SQLite files; establish deletion and retention policies before collecting sensitive content.
- **Compute:** local CPU/GPU supported by the upstream libraries. Set batch size, quantization, and sequence length according to hardware; no hardware autodetection or performance guarantee is implied.

## Training record example

```json
{"messages":[{"role":"user","content":"Review the supplied team-process description."},{"role":"assistant","content":"Separate observations from interpretations, note uncertainty, and offer a practical next step."}],"metadata":{"reviewed":true,"license":"CC0-1.0","source":"authored-example-001","category":"evidence_mapping","difficulty":"easy"}}
```

Use a license value that accurately describes the record. The example is illustrative and does not establish a license for other data.

## Local workflow

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
mmgym demo
mmgym rubric
pytest
mmgym train-sft --dataset data/reviewed-train.jsonl --model YOUR_REVIEWED_HF_MODEL --output-dir checkpoints/experiment-001
```

Training downloads and loads the configured model using Hugging Face libraries. Review the model license and hosting requirements first. Keep model cache and checkpoints outside public commits. Evaluate adapters against disjoint held-out scenarios and human-reviewed examples before any operational use.

## Iterative cycle

1. Frame a task with objective, constraints, success criteria, and prohibited actions.
2. Generate a candidate in a bounded run with limited tools and no escalation of permissions.
3. Evaluate technical correctness, evidence, supportive behavior, role boundaries, scope, and safety.
4. Store the candidate, rubric version, evidence, and reviewer status in the local ledger.
5. Revise reviewed data or prompts based on observed failures; do not blindly train on model-generated self-judgments.
6. Train a new experimental LoRA adapter.
7. Compare it with the baseline on the same held-out suite; inspect regressions by category.
8. Require human approval before changing any registry status or deployment.

The system supports task modeling and controlled experiments. It does not confer commander authority, prove subjective intent, or establish that a model is ethically safe merely because it passes a rubric.
