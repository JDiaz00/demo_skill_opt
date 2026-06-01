# SkillOpt Demo: Optimizing a Copilot Studio Skill

This project demonstrates how Microsoft's **SkillOpt** framework works by running its optimization loop with **real OpenAI API calls** on a skill document about creating agents in Microsoft Copilot Studio.

## What is SkillOpt?

SkillOpt (from Microsoft Research) treats natural-language skill documents as **trainable parameters** for frozen LLM agents. Instead of fine-tuning the model, you iteratively improve the instructions the model follows.

## Architecture: 3 LLM Roles

| Role | Purpose |
|------|---------|
| **Target Model** | Follows the skill document to produce an agent creation plan |
| **Scorer Model** | Evaluates the plan against scoring dimensions (completeness, clarity, etc.) |
| **Optimizer Model** | Analyzes scored trajectories and proposes bounded text edits to the skill |

All roles use `gpt-4o-mini` by default (configurable in `config.yaml`).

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
| `demo_skillopt.py` | Main script running the full optimization loop via OpenAI API |
| `config.yaml` | Hyperparameters, LLM models, scoring dimensions, and tasks |
| `best_skill.md` | Generated output -- the optimized skill after training |

## Setup

```bash
# Install dependencies
pip install openai pyyaml

# Set your OpenAI API key
export OPENAI_API_KEY='sk-...'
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

With `gpt-4o-mini` and the default config (2 epochs, 3 training tasks, 2 validation tasks), a full run typically costs under $0.05.
