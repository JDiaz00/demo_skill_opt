#!/usr/bin/env python3
"""
SkillOpt Demo: Real LLM-powered optimization loop for a Copilot Studio
agent-creation skill document, using the OpenAI API.

SkillOpt treats skill documents (.md) as trainable parameters for frozen LLM agents.
This demo runs the full training loop with three LLM roles:
  - Target Model: follows the skill to produce an agent plan
  - Scorer Model: evaluates the plan against scoring dimensions
  - Optimizer Model: proposes bounded edits to improve the skill
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# ---------------------------------------------------------------------------
# ANSI helpers
# ---------------------------------------------------------------------------
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    BLUE = "\033[94m"
    WHITE = "\033[97m"
    BG_GREEN = "\033[42m"
    BG_RED = "\033[41m"
    BG_YELLOW = "\033[43m"


def banner(text: str, color: str = C.CYAN) -> None:
    width = 72
    print(f"\n{color}{C.BOLD}{'=' * width}")
    print(f"  {text.center(width - 4)}")
    print(f"{'=' * width}{C.RESET}")


def section(text: str, color: str = C.MAGENTA) -> None:
    print(f"\n{color}{C.BOLD}--- {text} ---{C.RESET}")


def ok(text: str) -> None:
    print(f"  {C.GREEN}[OK]{C.RESET} {text}")


def fail(text: str) -> None:
    print(f"  {C.RED}[FAIL]{C.RESET} {text}")


def info(text: str) -> None:
    print(f"  {C.DIM}>{C.RESET} {text}")


def metric(label: str, value, fmt: str = ".3f", color: str = C.YELLOW) -> None:
    if isinstance(value, float):
        print(f"  {C.DIM}{label}:{C.RESET} {color}{value:{fmt}}{C.RESET}")
    else:
        print(f"  {C.DIM}{label}:{C.RESET} {color}{value}{C.RESET}")


def progress_bar(ratio: float, width: int = 30) -> str:
    filled = int(ratio * width)
    bar = f"{'█' * filled}{'░' * (width - filled)}"
    pct = ratio * 100
    return f"[{bar}] {pct:5.1f}%"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Edit:
    operation: str  # "ADD", "DELETE", "REPLACE"
    location: str
    old_text: Optional[str] = None
    new_text: Optional[str] = None
    reason: str = ""

    def describe(self) -> str:
        op_colors = {"ADD": C.GREEN, "DELETE": C.RED, "REPLACE": C.YELLOW}
        c = op_colors.get(self.operation.upper(), C.WHITE)
        lines = [f"  {c}{C.BOLD}[{self.operation.upper()}]{C.RESET} at {C.CYAN}{self.location}{C.RESET}"]
        if self.old_text:
            for line in self.old_text.strip().splitlines()[:3]:
                lines.append(f"    {C.RED}- {line.strip()}{C.RESET}")
        if self.new_text:
            for line in self.new_text.strip().splitlines()[:3]:
                lines.append(f"    {C.GREEN}+ {line.strip()}{C.RESET}")
        if self.reason:
            lines.append(f"    {C.DIM}Reason: {self.reason}{C.RESET}")
        return "\n".join(lines)


@dataclass
class TrajectoryResult:
    task_id: str
    task_name: str
    trajectory: str  # the target model's output
    scores: dict  # dimension -> score
    score_reasons: dict  # dimension -> reason
    gaps: list  # list of gap strings
    overall: float = 0.0


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0

    def add(self, prompt: int, completion: int):
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += prompt + completion
        self.calls += 1


@dataclass
class Config:
    epochs: int = 2
    batch_size: int = 2
    learning_rate: int = 3
    slow_update: bool = True
    gate_threshold: float = 0.0
    min_validation_score: float = 0.5
    scoring_dims: list = field(default_factory=list)
    training_tasks: list = field(default_factory=list)
    validation_tasks: list = field(default_factory=list)
    target_model: str = "gpt-4o-mini"
    optimizer_model: str = "gpt-4o-mini"
    scorer_model: str = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# API client wrapper with retry
# ---------------------------------------------------------------------------
class LLMClient:
    """Wraps OpenAI API calls with retry logic and token tracking."""

    # gpt-4o-mini pricing per 1M tokens (as of 2024)
    PRICING = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
    }

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.usage = {
            "target": TokenUsage(),
            "scorer": TokenUsage(),
            "optimizer": TokenUsage(),
        }
        self._client = None
        if not dry_run:
            try:
                from openai import OpenAI
            except ImportError:
                print(f"{C.RED}Error: openai package not installed. Run: pip install openai{C.RESET}")
                sys.exit(1)
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                print(f"{C.RED}Error: OPENAI_API_KEY environment variable not set.{C.RESET}")
                print(f"{C.DIM}  Export it: export OPENAI_API_KEY='sk-...' {C.RESET}")
                sys.exit(1)
            self._client = OpenAI(api_key=api_key)

    def call(
        self,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_retries: int = 3,
    ) -> str:
        """Make an API call with retry logic. Returns the response text."""
        info(f"{C.CYAN}API call [{role}]{C.RESET} model={model} json={json_mode}")

        if self.dry_run:
            info(f"{C.DIM}[DRY RUN] Would call {model} as {role}{C.RESET}")
            info(f"{C.DIM}  System prompt: {len(system_prompt)} chars{C.RESET}")
            info(f"{C.DIM}  User prompt: {len(user_prompt)} chars{C.RESET}")
            # Return plausible mock responses
            if role == "target":
                return "Step 1: Access Copilot Studio\nStep 2: Create new agent\nStep 3: Configure topics\nStep 4: Add actions\nStep 5: Test and publish"
            elif role == "scorer":
                return json.dumps({
                    "scores": {
                        "completeness": {"score": 0.5, "reason": "Dry run placeholder"},
                        "clarity": {"score": 0.5, "reason": "Dry run placeholder"},
                        "error_handling": {"score": 0.3, "reason": "Dry run placeholder"},
                        "best_practices": {"score": 0.4, "reason": "Dry run placeholder"},
                        "generative_ai": {"score": 0.2, "reason": "Dry run placeholder"},
                    },
                    "gaps": ["Dry run - no real evaluation"]
                })
            elif role == "optimizer":
                return json.dumps({"edits": []})
            return ""

        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3 if role == "optimizer" else 0.5,
            "max_tokens": 2000,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                response = self._client.chat.completions.create(**kwargs)
                text = response.choices[0].message.content or ""
                usage = response.usage
                if usage:
                    self.usage[role].add(usage.prompt_tokens, usage.completion_tokens)
                    info(f"{C.DIM}  tokens: {usage.prompt_tokens} in / {usage.completion_tokens} out{C.RESET}")

                # Validate JSON if expected
                if json_mode:
                    json.loads(text)  # will raise if invalid

                return text
            except json.JSONDecodeError as e:
                last_error = e
                info(f"{C.YELLOW}  JSON parse error (attempt {attempt}/{max_retries}), retrying...{C.RESET}")
                time.sleep(1.5 * attempt)
            except Exception as e:
                last_error = e
                info(f"{C.YELLOW}  API error (attempt {attempt}/{max_retries}): {e}{C.RESET}")
                time.sleep(2.0 * attempt)

        fail(f"All {max_retries} retries exhausted for {role} call: {last_error}")
        if json_mode:
            if role == "scorer":
                return json.dumps({"scores": {}, "gaps": ["API call failed"]})
            return json.dumps({"edits": []})
        return ""

    def cost_estimate(self) -> float:
        total = 0.0
        for role, usage in self.usage.items():
            pricing = self.PRICING.get("gpt-4o-mini", {"input": 0.15, "output": 0.60})
            cost = (usage.prompt_tokens / 1_000_000) * pricing["input"] + \
                   (usage.completion_tokens / 1_000_000) * pricing["output"]
            total += cost
        return total


# ---------------------------------------------------------------------------
# Skill document manager
# ---------------------------------------------------------------------------
class SkillDocument:
    def __init__(self, text: str):
        self.text = text
        self.history: list[str] = [text]
        self.edit_log: list[Edit] = []

    def apply_edit(self, edit: Edit) -> bool:
        new_text = self.text
        op = edit.operation.upper()
        if op == "REPLACE" and edit.old_text and edit.new_text:
            if edit.old_text in new_text:
                new_text = new_text.replace(edit.old_text, edit.new_text, 1)
            else:
                return False
        elif op == "ADD" and edit.new_text:
            if edit.location and "end" in edit.location.lower():
                new_text = new_text.rstrip() + "\n\n" + edit.new_text
            elif edit.location and "after" in edit.location.lower():
                # Try to find a marker in the location description
                # Look for quoted text or section headers
                marker = None
                for ch in ["'", '"']:
                    if ch in edit.location:
                        parts = edit.location.split(ch)
                        if len(parts) >= 3:
                            marker = parts[1]
                            break
                if marker and marker in new_text:
                    idx = new_text.index(marker) + len(marker)
                    next_nl = new_text.find("\n\n", idx)
                    if next_nl == -1:
                        next_nl = len(new_text)
                    new_text = new_text[:next_nl] + "\n\n" + edit.new_text + new_text[next_nl:]
                else:
                    new_text = new_text.rstrip() + "\n\n" + edit.new_text
            else:
                new_text = new_text.rstrip() + "\n\n" + edit.new_text
        elif op == "DELETE" and edit.old_text:
            new_text = new_text.replace(edit.old_text, "", 1)
        else:
            return False

        if new_text != self.text:
            self.text = new_text
            self.history.append(new_text)
            self.edit_log.append(edit)
            return True
        return False

    def copy(self) -> "SkillDocument":
        sd = SkillDocument(self.text)
        sd.history = list(self.history)
        sd.edit_log = list(self.edit_log)
        return sd

    def char_diff(self) -> int:
        if len(self.history) < 2:
            return 0
        return len(self.history[-1]) - len(self.history[-2])

    def snapshot_hash(self) -> str:
        return hashlib.md5(self.text.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Core SkillOpt functions
# ---------------------------------------------------------------------------
def collect_trajectory(client: LLMClient, model: str, skill_text: str, task: dict) -> str:
    """Target model follows the skill to create an agent plan."""
    system_prompt = (
        "You are an agent builder using Microsoft Copilot Studio. "
        "You must follow the provided skill document EXACTLY to create an agent. "
        "If the skill document doesn't cover something you need, explicitly note it as a GAP. "
        "Produce a detailed step-by-step plan."
    )
    user_prompt = (
        f"## Skill Document\n\n{skill_text}\n\n"
        f"## Task\n\n"
        f"**{task['name']}**: {task['description']}\n"
        f"Difficulty: {task.get('difficulty', 'medium')}\n\n"
        f"Create a detailed step-by-step agent creation plan following the skill document above. "
        f"For each step, reference which part of the skill document you're following. "
        f"Note any GAPS where the skill document is insufficient."
    )
    return client.call("target", model, system_prompt, user_prompt)


def score_trajectory(
    client: LLMClient, model: str, trajectory: str, task: dict, dimensions: list[dict]
) -> tuple[dict, dict, list]:
    """Scorer model evaluates a trajectory against dimensions. Returns (scores, reasons, gaps)."""
    dim_desc = "\n".join(
        f"- {d['name']} (weight {d['weight']}): {d['description']}"
        for d in dimensions
    )
    system_prompt = (
        "You are an expert evaluator of AI agent creation plans for Microsoft Copilot Studio. "
        "Score the given plan on each dimension. Be critical and specific. "
        "You MUST return valid JSON with this exact structure:\n"
        '{"scores": {"dimension_name": {"score": 0.0-1.0, "reason": "brief reason"}}, '
        '"gaps": ["list of specific gaps or failures"]}'
    )
    user_prompt = (
        f"## Task\n{task['name']}: {task['description']}\n\n"
        f"## Scoring Dimensions\n{dim_desc}\n\n"
        f"## Agent Creation Plan to Evaluate\n{trajectory}\n\n"
        f"Score this plan on each dimension (0.0 = terrible, 1.0 = perfect). "
        f"Be honest and critical. List specific gaps."
    )
    raw = client.call("scorer", model, system_prompt, user_prompt, json_mode=True)
    try:
        data = json.loads(raw)
        scores = {}
        reasons = {}
        for dim in dimensions:
            name = dim["name"]
            entry = data.get("scores", {}).get(name, {})
            if isinstance(entry, dict):
                scores[name] = float(entry.get("score", 0.0))
                reasons[name] = entry.get("reason", "")
            elif isinstance(entry, (int, float)):
                scores[name] = float(entry)
                reasons[name] = ""
            else:
                scores[name] = 0.0
                reasons[name] = "parse error"
        gaps = data.get("gaps", [])
        return scores, reasons, gaps
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        fail(f"Scorer JSON parse error: {e}")
        scores = {d["name"]: 0.0 for d in dimensions}
        reasons = {d["name"]: "parse error" for d in dimensions}
        return scores, reasons, ["Scorer response was invalid"]


def propose_edits(
    client: LLMClient,
    model: str,
    skill_text: str,
    trajectories: list[TrajectoryResult],
    learning_rate: int,
    dimensions: list[dict],
) -> list[Edit]:
    """Optimizer model proposes edits based on scored trajectories."""
    # Find worst dimensions
    dim_avgs = {}
    for dim in dimensions:
        name = dim["name"]
        vals = [t.scores.get(name, 0.0) for t in trajectories]
        dim_avgs[name] = sum(vals) / len(vals) if vals else 0.0
    worst_dims = sorted(dim_avgs.items(), key=lambda x: x[1])[:3]
    worst_str = ", ".join(f"{name} ({avg:.2f})" for name, avg in worst_dims)

    # Summarize trajectories
    traj_summary = ""
    for t in trajectories:
        score_str = ", ".join(f"{k}={v:.2f}" for k, v in t.scores.items())
        gaps_str = "; ".join(t.gaps[:3]) if t.gaps else "none noted"
        traj_summary += (
            f"\n### Task: {t.task_name} (overall: {t.overall:.2f})\n"
            f"Scores: {score_str}\n"
            f"Gaps: {gaps_str}\n"
            f"Trajectory excerpt: {t.trajectory[:300]}...\n"
        )

    system_prompt = (
        "You are a skill document optimizer. Your job is to propose specific, bounded edits "
        "to improve a skill document so that an agent following it will perform better. "
        "You MUST return valid JSON with this exact structure:\n"
        '{"edits": [{"operation": "ADD|DELETE|REPLACE", "location": "description of where", '
        '"old_text": "exact text to find (for REPLACE/DELETE, null for ADD)", '
        '"new_text": "new text (for ADD/REPLACE, null for DELETE)", '
        '"reason": "why this edit helps"}]}\n\n'
        "IMPORTANT:\n"
        "- For REPLACE, old_text must be an EXACT substring of the current document\n"
        "- Keep old_text short enough to be unique (1-3 lines)\n"
        "- Each edit should be small and focused\n"
        f"- Propose at most {learning_rate} edits"
    )
    user_prompt = (
        f"## Current Skill Document\n\n{skill_text}\n\n"
        f"## Worst-Scoring Dimensions\n{worst_str}\n\n"
        f"## Scored Trajectories\n{traj_summary}\n\n"
        f"Propose up to {learning_rate} edits to improve the skill document. "
        f"Focus on the worst-scoring dimensions. Each edit should be specific and bounded."
    )

    raw = client.call("optimizer", model, system_prompt, user_prompt, json_mode=True)
    try:
        data = json.loads(raw)
        edits = []
        for e in data.get("edits", [])[:learning_rate]:
            edits.append(Edit(
                operation=e.get("operation", "ADD").upper(),
                location=e.get("location", "end of document"),
                old_text=e.get("old_text"),
                new_text=e.get("new_text"),
                reason=e.get("reason", ""),
            ))
        return edits
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        fail(f"Optimizer JSON parse error: {e}")
        return []


def score_tasks(
    client: LLMClient,
    scorer_model: str,
    target_model: str,
    skill_text: str,
    tasks: list[dict],
    dimensions: list[dict],
) -> list[TrajectoryResult]:
    """Run trajectory collection + scoring for a set of tasks."""
    results = []
    for task in tasks:
        trajectory = collect_trajectory(client, target_model, skill_text, task)

        # Show trajectory excerpt
        excerpt = trajectory[:150].replace("\n", " ")
        info(f"Trajectory ({task['id']}): {excerpt}...")

        scores, reasons, gaps = score_trajectory(client, scorer_model, trajectory, task, dimensions)

        weights = {d["name"]: d["weight"] for d in dimensions}
        overall = sum(scores.get(n, 0.0) * weights.get(n, 0.0) for n in scores)

        result = TrajectoryResult(
            task_id=task["id"],
            task_name=task["name"],
            trajectory=trajectory,
            scores=scores,
            score_reasons=reasons,
            gaps=gaps,
            overall=round(overall, 3),
        )
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
def load_config(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)

    cfg = Config()
    llm = raw.get("llm", {})
    cfg.target_model = llm.get("target_model", "gpt-4o-mini")
    cfg.optimizer_model = llm.get("optimizer_model", "gpt-4o-mini")
    cfg.scorer_model = llm.get("scorer_model", "gpt-4o-mini")

    opt = raw.get("optimizer", {})
    cfg.epochs = opt.get("epochs", 2)
    cfg.batch_size = opt.get("batch_size", 2)
    cfg.learning_rate = opt.get("textual_learning_rate", 3)
    cfg.slow_update = opt.get("slow_update", True)

    val = raw.get("validation", {})
    cfg.gate_threshold = val.get("gate_threshold", 0.0)
    cfg.min_validation_score = val.get("min_validation_score", 0.5)

    cfg.scoring_dims = raw.get("scoring", {}).get("dimensions", [])
    cfg.training_tasks = raw.get("training_tasks", [])
    cfg.validation_tasks = raw.get("validation_tasks", [])
    return cfg


# ---------------------------------------------------------------------------
# Main optimization loop
# ---------------------------------------------------------------------------
def run_demo(dry_run: bool = False):
    base_dir = Path(__file__).parent
    cfg = load_config(str(base_dir / "config.yaml"))
    skill_text = (base_dir / "initial_skill.md").read_text(encoding="utf-8")

    client = LLMClient(dry_run=dry_run)

    banner("SkillOpt Demo: Optimizing a Copilot Studio Skill")
    if dry_run:
        print(f"\n  {C.BG_YELLOW}{C.BOLD} DRY RUN MODE {C.RESET} — no API calls will be made")
    print(f"\n  {C.DIM}Framework concept: github.com/microsoft/SkillOpt{C.RESET}")
    print(f"  {C.DIM}Skill documents are trainable parameters for frozen LLM agents.{C.RESET}")
    print(f"  {C.DIM}Using real OpenAI API calls for trajectory, scoring, and optimization.{C.RESET}")

    section("Configuration")
    metric("Epochs", cfg.epochs, color=C.CYAN)
    metric("Batch size", cfg.batch_size, color=C.CYAN)
    metric("Textual learning rate (max edits/step)", cfg.learning_rate, color=C.CYAN)
    metric("Target model", cfg.target_model, color=C.CYAN)
    metric("Scorer model", cfg.scorer_model, color=C.CYAN)
    metric("Optimizer model", cfg.optimizer_model, color=C.CYAN)
    metric("Training tasks", len(cfg.training_tasks), color=C.CYAN)
    metric("Validation tasks", len(cfg.validation_tasks), color=C.CYAN)
    metric("Scoring dimensions", len(cfg.scoring_dims), color=C.CYAN)

    skill = SkillDocument(skill_text)

    section("Initial Skill Document")
    info(f"Length: {len(skill.text)} chars, hash: {skill.snapshot_hash()}")
    info(f"Sections: {skill.text.count('###')} subsections")

    # --- Baseline scoring ---
    banner("Baseline Scoring", color=C.YELLOW)
    baseline_results = score_tasks(
        client, cfg.scorer_model, cfg.target_model,
        skill.text, cfg.training_tasks, cfg.scoring_dims
    )
    for r in baseline_results:
        status = C.GREEN if r.overall >= 0.5 else C.RED
        print(f"\n  {C.DIM}Task {r.task_id}:{C.RESET} {r.task_name}")
        print(f"    {status}overall={r.overall:.3f}{C.RESET}")
        for dim, score in r.scores.items():
            reason = r.score_reasons.get(dim, "")
            dim_color = C.GREEN if score >= 0.6 else (C.YELLOW if score >= 0.4 else C.RED)
            print(f"    {C.DIM}{dim}:{C.RESET} {dim_color}{score:.2f}{C.RESET}  {C.DIM}{reason[:60]}{C.RESET}")
        if r.gaps:
            print(f"    {C.RED}Gaps: {'; '.join(r.gaps[:3])}{C.RESET}")

    baseline_avg = sum(r.overall for r in baseline_results) / len(baseline_results)
    print(f"\n  {C.BOLD}Baseline average: {C.YELLOW}{baseline_avg:.3f}{C.RESET}")

    # --- Optimization loop ---
    best_val_score = 0.0
    epoch_metrics = []

    for epoch in range(cfg.epochs):
        banner(f"Epoch {epoch + 1}/{cfg.epochs}", color=C.BLUE)

        # Batch the training tasks
        tasks = cfg.training_tasks[:]
        batches = [tasks[i:i + cfg.batch_size] for i in range(0, len(tasks), cfg.batch_size)]

        epoch_train_scores = []

        for b_idx, batch in enumerate(batches):
            section(f"Epoch {epoch + 1} | Batch {b_idx + 1}/{len(batches)}")

            # Step 1: Trajectory Collection + Scoring
            print(f"\n  {C.CYAN}{C.BOLD}Step 1: Trajectory Collection & Scoring{C.RESET}")
            batch_results = score_tasks(
                client, cfg.scorer_model, cfg.target_model,
                skill.text, batch, cfg.scoring_dims
            )
            for r in batch_results:
                epoch_train_scores.append(r.overall)
                status = C.GREEN if r.overall >= 0.5 else C.RED
                print(f"    {C.DIM}{r.task_id}:{C.RESET} {r.task_name[:40]:<40} {status}{r.overall:.3f}{C.RESET}")
                if r.gaps:
                    print(f"       {C.DIM}gaps: {'; '.join(r.gaps[:2])}{C.RESET}")

            # Step 2: Optimizer proposes edits
            print(f"\n  {C.YELLOW}{C.BOLD}Step 2: Optimizer Proposes Edits{C.RESET}")
            proposed_edits = propose_edits(
                client, cfg.optimizer_model, skill.text,
                batch_results, cfg.learning_rate, cfg.scoring_dims
            )

            if not proposed_edits:
                info("No edits proposed (optimizer found no improvements)")
                continue

            print(f"  {C.DIM}Proposed {len(proposed_edits)} edit(s):{C.RESET}")
            for edit in proposed_edits:
                print(edit.describe())

            # Step 3: Validation Gating
            print(f"\n  {C.MAGENTA}{C.BOLD}Step 3: Validation Gating{C.RESET}")

            # Score validation set with CURRENT skill
            info("Scoring validation tasks with CURRENT skill...")
            val_before_results = score_tasks(
                client, cfg.scorer_model, cfg.target_model,
                skill.text, cfg.validation_tasks, cfg.scoring_dims
            )
            avg_val_before = sum(r.overall for r in val_before_results) / len(val_before_results)

            # Apply edits to a COPY
            skill_copy = skill.copy()
            applied_count = 0
            for edit in proposed_edits:
                if skill_copy.apply_edit(edit):
                    applied_count += 1

            if applied_count == 0:
                info("No edits could be applied (text not found). Skipping gate.")
                continue

            info(f"Applied {applied_count}/{len(proposed_edits)} edits to candidate skill")

            # Score validation set with EDITED skill
            info("Scoring validation tasks with EDITED skill...")
            val_after_results = score_tasks(
                client, cfg.scorer_model, cfg.target_model,
                skill_copy.text, cfg.validation_tasks, cfg.scoring_dims
            )
            avg_val_after = sum(r.overall for r in val_after_results) / len(val_after_results)

            delta_val = avg_val_after - avg_val_before
            print(f"    Validation before: {C.YELLOW}{avg_val_before:.3f}{C.RESET}")
            print(f"    Validation after:  {C.YELLOW}{avg_val_after:.3f}{C.RESET}")
            print(f"    Delta:             {C.YELLOW}{delta_val:+.3f}{C.RESET}")

            if delta_val >= cfg.gate_threshold and avg_val_after >= cfg.min_validation_score:
                print(f"    {C.BG_GREEN}{C.BOLD} GATE: ACCEPTED {C.RESET} (delta={delta_val:+.3f} >= threshold={cfg.gate_threshold})")
                # Apply edits to the real skill
                for edit in proposed_edits:
                    applied = skill.apply_edit(edit)
                    if applied:
                        ok(f"Applied: {edit.operation} at {edit.location[:50]}")
                    else:
                        fail(f"Could not apply: {edit.operation} at {edit.location[:50]}")
                best_val_score = max(best_val_score, avg_val_after)
                info(f"Skill doc: {len(skill.text)} chars (+{skill.char_diff():+d}), hash: {skill.snapshot_hash()}")
            else:
                print(f"    {C.BG_RED}{C.BOLD} GATE: REJECTED {C.RESET} (improvement insufficient or below min validation)")
                info("Edits discarded; skill unchanged this step")

        # Epoch summary
        avg_train = sum(epoch_train_scores) / len(epoch_train_scores) if epoch_train_scores else 0
        epoch_metrics.append({
            "epoch": epoch + 1,
            "avg_train_score": round(avg_train, 3),
            "best_val_score": round(best_val_score, 3),
            "skill_length": len(skill.text),
            "total_edits": len(skill.edit_log),
        })

        section(f"Epoch {epoch + 1} Summary")
        metric("Avg training score", avg_train)
        metric("Best validation score", best_val_score)
        metric("Skill document length", f"{len(skill.text)} chars")
        metric("Total edits applied", len(skill.edit_log))
        print(f"  {C.DIM}Progress: {C.RESET}{progress_bar(min(1.0, best_val_score))}")

    # --- Final results ---
    banner("Optimization Complete", color=C.GREEN)

    section("Score Progression")
    print(f"\n  {'Epoch':<8} {'Train Avg':<12} {'Best Val':<12} {'Skill Len':<12} {'Edits':<8}")
    print(f"  {'-' * 52}")
    print(f"  {'base':<8} {baseline_avg:<12.3f} {'---':<12} {len(skill_text):<12} {0:<8}")
    for m in epoch_metrics:
        print(f"  {m['epoch']:<8} {m['avg_train_score']:<12.3f} {m['best_val_score']:<12.3f} {m['skill_length']:<12} {m['total_edits']:<8}")

    improvement = epoch_metrics[-1]["avg_train_score"] - baseline_avg if epoch_metrics else 0
    section("Key Results")
    metric("Baseline score", baseline_avg)
    metric("Final training score", epoch_metrics[-1]["avg_train_score"] if epoch_metrics else 0)
    metric("Improvement", f"{improvement:+.3f} ({improvement / max(baseline_avg, 0.001) * 100:+.1f}%)", color=C.GREEN)
    metric("Total edits applied", len(skill.edit_log))
    metric("Final skill length", f"{len(skill.text)} chars (was {len(skill_text)})")

    # Token usage summary
    section("Token Usage & Cost")
    total_tokens = 0
    for role, usage in client.usage.items():
        total_tokens += usage.total_tokens
        metric(f"{role} calls", usage.calls, color=C.CYAN)
        metric(f"{role} tokens", f"{usage.prompt_tokens:,} in / {usage.completion_tokens:,} out", color=C.CYAN)
    metric("Total tokens", f"{total_tokens:,}", color=C.YELLOW)
    cost = client.cost_estimate()
    metric("Estimated cost", f"${cost:.4f}", color=C.GREEN if cost < 0.10 else C.YELLOW)

    # Write the optimized skill
    output_path = base_dir / "best_skill.md"
    output_path.write_text(skill.text, encoding="utf-8")
    ok(f"Optimized skill written to: {output_path}")

    section("Edit History")
    if skill.edit_log:
        for i, edit in enumerate(skill.edit_log, 1):
            print(f"  {C.DIM}{i}.{C.RESET} {edit.operation.upper():<8} {edit.location[:60]}")
    else:
        info("No edits were applied (all gates may have rejected)")

    print(f"\n  {C.DIM}The optimized skill document sections:{C.RESET}")
    for heading in skill.text.split("\n"):
        if heading.strip().startswith("##"):
            print(f"    {C.CYAN}{heading.strip()}{C.RESET}")

    banner("Demo complete. Compare initial_skill.md vs best_skill.md to see the evolution.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkillOpt Demo with real OpenAI API calls")
    parser.add_argument("--dry-run", action="store_true", help="Show what API calls would be made without calling the API")
    args = parser.parse_args()
    run_demo(dry_run=args.dry_run)
