# SkillOpt Demo: Optimizing a Copilot Studio Skill

This project demonstrates Microsoft's **SkillOpt** framework by running its optimization loop using the **real SkillOpt package** (cloned and installed from [github.com/microsoft/SkillOpt](https://github.com/microsoft/SkillOpt)) with OpenAI-compatible backends on a skill document about creating agents in Microsoft Copilot Studio.

## What is SkillOpt?

SkillOpt (from Microsoft Research) treats natural-language skill documents as **trainable parameters** for frozen LLM agents. Instead of fine-tuning the model, you iteratively improve the instructions the model follows.

## Architecture: 3 LLM Roles

| Role | SkillOpt API | Purpose |
|------|-------------|---------|
| **Target Model** | `chat_target()` | Follows the skill document to produce an agent creation plan |
| **Scorer Model** | `chat_optimizer()` | Evaluates trajectories and scores them on multiple dimensions |
| **Optimizer Model** | `chat_optimizer()` | Analyzes scored trajectories and proposes bounded edits using `analyst_error` prompt template |

Both scorer and optimizer share the `chat_optimizer()` API but serve distinct roles in the loop. All roles use `gpt-4o-mini` by default via OpenAI-compatible mode (configurable in `config.yaml`).

## SkillOpt APIs Used

| API | Purpose |
|-----|---------|
| `configure_azure_openai()` | Backend setup with `auth_mode="openai_compatible"` |
| `chat_target()` / `chat_optimizer()` | LLM calls for target and optimizer/scorer roles |
| `apply_patch_with_report()` | Apply edits using SkillOpt's `Edit`/`Patch` types |
| `evaluate_gate()` | Validation gating with `GateResult`/`GateAction` |
| `load_prompt("analyst_error")` | Optimizer's edit proposal prompt template |
| `extract_json()` | Parse structured JSON from LLM responses |
| `skill_hash()` | Document hashing for change tracking |
| `get_token_summary()` | Token usage telemetry |

## The Optimization Loop

1. **Trajectory Collection** -- The target model follows the current skill to create agent plans for each training task
2. **Scoring** -- The scorer model evaluates each plan on 5 dimensions and returns JSON scores
3. **Optimizer-Driven Edits** -- The optimizer model analyzes failures and proposes bounded text edits (ADD/DELETE/REPLACE)
4. **Validation Gating** -- Edits are only accepted if they improve scores on held-out validation tasks

Key insight: the "textual learning rate" limits how many edits per step, preventing catastrophic rewrites.

## Files

| File | Purpose |
|------|---------|
| `initial_skill.md` | Seed skill document (the "initial weights") |
| `demo_skillopt.py` | Main script running the full optimization loop using the real SkillOpt package |
| `SkillOpt/` | The real SkillOpt package (cloned from Microsoft's repo, installed locally) |
| `config.yaml` | Hyperparameters, LLM models, scoring dimensions, and tasks |
| `best_skill.md` | Generated output -- the optimized skill after training |

## Setup

```bash
# Clone the real SkillOpt package from Microsoft
git clone https://github.com/microsoft/SkillOpt.git

# Install SkillOpt
pip install -e ./SkillOpt

# Install other dependencies
pip install pyyaml openai

# Set your OpenAI API key
export OPENAI_API_KEY="sk-..."

# Run the demo
python demo_skillopt.py
```

## Running

```bash
# Full run with real API calls
python demo_skillopt.py

# Dry run (shows what calls would be made, no API usage)
python demo_skillopt.py --dry-run
```

## Configuration

Edit `config.yaml` to change:
- **LLM models**: `llm.target_model`, `llm.scorer_model`, `llm.optimizer_model`
- **Epochs and batch size**: `optimizer.epochs`, `optimizer.batch_size`
- **Textual learning rate**: max edits per optimization step
- **Scoring dimensions**: weights and descriptions for evaluation criteria
- **Tasks**: training and validation task sets

## What You'll See

The demo runs 2 epochs of optimization, showing:
- Each API call with token usage
- Trajectory summaries from the target model
- Per-dimension scores with reasons
- Proposed edits with diffs
- Validation gating decisions (accept/reject)
- Score progression across epochs
- Total token usage and estimated cost

## Cost

With `gpt-4o-mini` and the default config (2 epochs, 3 training tasks, 2 validation tasks), a full run costs approximately $0.01 USD.

## Links

- [SkillOpt Repository (Microsoft)](https://github.com/microsoft/SkillOpt)
- [SkillOpt Paper (Microsoft Research)](https://www.microsoft.com/en-us/research/publication/skillopt/)
