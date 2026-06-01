#!/usr/bin/env python3
"""
SkillOpt Demo: Real SkillOpt-powered optimization loop for a Copilot Studio
agent-creation skill document.

Uses the actual SkillOpt package (github.com/microsoft/SkillOpt) with
OpenAI-compatible backends for trajectory collection, scoring, and optimization.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

# SkillOpt imports
from skillopt.model import (
    set_optimizer_backend, set_target_backend,
    set_optimizer_deployment, set_target_deployment,
    configure_azure_openai,
    chat_optimizer, chat_target,
    get_token_summary, reset_token_tracker,
)
from skillopt import Edit, EditOp, Patch, GateResult, GateAction
from skillopt.optimizer.skill import apply_patch_with_report
from skillopt.evaluation.gate import evaluate_gate
from skillopt.utils import extract_json, skill_hash
from skillopt.prompts import load_prompt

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
# Config
# ---------------------------------------------------------------------------
def load_config(path: str) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return raw


# ---------------------------------------------------------------------------
# Core functions using SkillOpt APIs
# ---------------------------------------------------------------------------

def collect_trajectory(skill_text: str, task: dict, dry_run: bool = False) -> tuple[str, dict]:
    """Use chat_target to have the target model follow the skill."""
    system_prompt = (
        "You are an agent builder using Microsoft Copilot Studio. "
        "You must follow the provided skill document EXACTLY to create an agent. "
        "If the skill document doesn't cover something you need, explicitly note it as a GAP. "
        "Produce a detailed step-by-step plan.\n\n"
        f"## Skill Document\n\n{skill_text}"
    )
    user_prompt = (
        f"**{task['name']}**: {task['description']}\n"
        f"Difficulty: {task.get('difficulty', 'medium')}\n\n"
        f"Create a detailed step-by-step agent creation plan following the skill document above. "
        f"For each step, reference which part of the skill document you're following. "
        f"Note any GAPS where the skill document is insufficient."
    )

    if dry_run:
        info(f"{C.DIM}[DRY RUN] chat_target for task '{task['name']}'{C.RESET}")
        return "Step 1: Access Copilot Studio\nStep 2: Create new agent\nStep 3: Configure topics\nStep 4: Add actions\nStep 5: Test and publish", {}

    text, stats = chat_target(
        system=system_prompt,
        user=user_prompt,
        max_completion_tokens=2000,
        retries=3,
        stage="target",
    )
    info(f"{C.CYAN}chat_target{C.RESET} tokens: {stats.get('completion_tokens', '?')} out")
    return text, stats


def score_trajectory(trajectory: str, task: dict, dimensions: list[dict], dry_run: bool = False) -> tuple[dict, dict, list]:
    """Use chat_optimizer to score a trajectory. Returns (scores, reasons, gaps)."""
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

    if dry_run:
        info(f"{C.DIM}[DRY RUN] chat_optimizer (scorer) for '{task['name']}'{C.RESET}")
        scores = {d["name"]: 0.5 for d in dimensions}
        reasons = {d["name"]: "Dry run placeholder" for d in dimensions}
        return scores, reasons, ["Dry run - no real evaluation"]

    text, stats = chat_optimizer(
        system=system_prompt,
        user=user_prompt,
        max_completion_tokens=2000,
        retries=3,
        stage="optimizer",
    )
    info(f"{C.CYAN}chat_optimizer (scorer){C.RESET} tokens: {stats.get('completion_tokens', '?')} out")

    try:
        data = extract_json(text)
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
    except Exception as e:
        fail(f"Score parse error: {e}")
        scores = {d["name"]: 0.0 for d in dimensions}
        reasons = {d["name"]: "parse error" for d in dimensions}
        return scores, reasons, ["Score response was invalid"]


def compute_weighted_score(scores: dict, dimensions: list[dict]) -> float:
    weights = {d["name"]: d["weight"] for d in dimensions}
    return sum(scores.get(n, 0.0) * weights.get(n, 0.0) for n in scores)


def run_scoring_pass(skill_text: str, tasks: list[dict], dimensions: list[dict], dry_run: bool = False) -> list[dict]:
    """Collect trajectories and score them. Returns list of result dicts."""
    results = []
    for task in tasks:
        trajectory, _ = collect_trajectory(skill_text, task, dry_run=dry_run)
        excerpt = trajectory[:150].replace("\n", " ")
        info(f"Trajectory ({task['id']}): {excerpt}...")

        scores, reasons, gaps = score_trajectory(trajectory, task, dimensions, dry_run=dry_run)
        overall = compute_weighted_score(scores, dimensions)

        results.append({
            "task_id": task["id"],
            "task_name": task["name"],
            "trajectory": trajectory,
            "scores": scores,
            "score_reasons": reasons,
            "gaps": gaps,
            "overall": round(overall, 3),
        })
    return results


def propose_patch(skill_text: str, results: list[dict], learning_rate: int, dimensions: list[dict], dry_run: bool = False) -> Patch | None:
    """Use the analyst_error prompt template with chat_optimizer to propose a Patch."""
    # Build trajectory summary for the prompt
    dim_avgs = {}
    for dim in dimensions:
        name = dim["name"]
        vals = [r["scores"].get(name, 0.0) for r in results]
        dim_avgs[name] = sum(vals) / len(vals) if vals else 0.0
    worst_dims = sorted(dim_avgs.items(), key=lambda x: x[1])[:3]
    worst_str = ", ".join(f"{name} ({avg:.2f})" for name, avg in worst_dims)

    traj_summary = ""
    for r in results:
        score_str = ", ".join(f"{k}={v:.2f}" for k, v in r["scores"].items())
        gaps_str = "; ".join(r["gaps"][:3]) if r["gaps"] else "none noted"
        traj_summary += (
            f"\n### Task: {r['task_name']} (overall: {r['overall']:.2f})\n"
            f"Scores: {score_str}\n"
            f"Gaps: {gaps_str}\n"
            f"Trajectory excerpt: {r['trajectory'][:300]}...\n"
        )

    # Load the analyst_error prompt template from SkillOpt
    try:
        analyst_template = load_prompt("analyst_error")
        info(f"Loaded analyst_error prompt template ({len(analyst_template)} chars)")
    except Exception as e:
        info(f"Could not load analyst_error template: {e}, using fallback")
        analyst_template = None

    if analyst_template:
        system_prompt = analyst_template
        user_prompt = (
            f"## Current Skill Document\n\n{skill_text}\n\n"
            f"## Worst-Scoring Dimensions\n{worst_str}\n\n"
            f"## Scored Trajectories\n{traj_summary}\n\n"
            f"Propose up to {learning_rate} edits to improve the skill document. "
            f"Focus on the worst-scoring dimensions. Return a JSON object with a "
            f'"patch" key containing "edits" (list) and "reasoning" (string). '
            f"Each edit should have: op (append|insert_after|replace|delete), "
            f"content, target, support_count, source_type, merge_level."
        )
    else:
        system_prompt = (
            "You are a skill document optimizer. Propose specific, bounded edits. "
            "Return JSON with a 'patch' key containing 'edits' (list) and 'reasoning' (string). "
            "Each edit: {op, content, target, support_count, source_type, merge_level}. "
            f"op must be one of: append, insert_after, replace, delete. "
            f"Propose at most {learning_rate} edits."
        )
        user_prompt = (
            f"## Current Skill Document\n\n{skill_text}\n\n"
            f"## Worst-Scoring Dimensions\n{worst_str}\n\n"
            f"## Scored Trajectories\n{traj_summary}\n\n"
            f"Propose up to {learning_rate} edits."
        )

    if dry_run:
        info(f"{C.DIM}[DRY RUN] chat_optimizer (analyst) would propose edits{C.RESET}")
        return None

    text, stats = chat_optimizer(
        system=system_prompt,
        user=user_prompt,
        max_completion_tokens=4000,
        retries=5,
        stage="optimizer",
    )
    info(f"{C.CYAN}chat_optimizer (analyst){C.RESET} tokens: {stats.get('completion_tokens', '?')} out")

    try:
        data = extract_json(text)
        patch_data = data.get("patch", data)  # might be top-level or nested
        edits_raw = patch_data.get("edits", [])[:learning_rate]
        reasoning = patch_data.get("reasoning", "optimizer-proposed edits")

        edits = []
        for e in edits_raw:
            op_str = e.get("op", "append")
            # Map to EditOp
            op_map = {"append": "append", "insert_after": "insert_after", "replace": "replace", "delete": "delete"}
            op = op_map.get(op_str, "append")
            edit = Edit(
                op=op,
                content=e.get("content", ""),
                target=e.get("target", ""),
                support_count=e.get("support_count", 1),
                source_type=e.get("source_type", "optimizer"),
                merge_level=e.get("merge_level", "edit"),
            )
            edits.append(edit)

        if not edits:
            return None

        return Patch(edits=edits, reasoning=reasoning)
    except Exception as e:
        fail(f"Patch parse error: {e}")
        return None


def display_patch(patch: Patch) -> None:
    """Pretty-print a SkillOpt Patch."""
    print(f"  {C.DIM}Reasoning: {patch.reasoning[:120]}{C.RESET}")
    for i, edit in enumerate(patch.edits, 1):
        op_colors = {"append": C.GREEN, "insert_after": C.GREEN, "replace": C.YELLOW, "delete": C.RED}
        c = op_colors.get(edit.op, C.WHITE)
        print(f"  {c}{C.BOLD}[{i}. {edit.op.upper()}]{C.RESET} target={C.CYAN}{edit.target[:60]}{C.RESET}")
        if edit.content:
            for line in edit.content.strip().splitlines()[:3]:
                print(f"    {C.GREEN}+ {line.strip()}{C.RESET}")
        print(f"    {C.DIM}support_count={edit.support_count} source={edit.source_type} merge={edit.merge_level}{C.RESET}")


# ---------------------------------------------------------------------------
# Main optimization loop
# ---------------------------------------------------------------------------
def run_demo(dry_run: bool = False):
    base_dir = Path(__file__).parent
    raw_cfg = load_config(str(base_dir / "config.yaml"))
    skill_text = (base_dir / "initial_skill.md").read_text(encoding="utf-8")

    # Extract config values
    llm_cfg = raw_cfg.get("llm", {})
    opt_cfg = raw_cfg.get("optimizer", {})
    val_cfg = raw_cfg.get("validation", {})
    dimensions = raw_cfg.get("scoring", {}).get("dimensions", [])
    training_tasks = raw_cfg.get("training_tasks", [])
    validation_tasks = raw_cfg.get("validation_tasks", [])

    target_model = llm_cfg.get("target_model", "gpt-4o-mini")
    optimizer_model = llm_cfg.get("optimizer_model", "gpt-4o-mini")
    auth_mode = llm_cfg.get("auth_mode", "openai_compatible")
    endpoint = llm_cfg.get("endpoint", "https://api.openai.com/v1")

    epochs = opt_cfg.get("epochs", 2)
    batch_size = opt_cfg.get("batch_size", 2)
    learning_rate = opt_cfg.get("textual_learning_rate", 3)
    gate_threshold = val_cfg.get("gate_threshold", 0.0)
    min_val_score = val_cfg.get("min_validation_score", 0.5)

    # --- Configure SkillOpt backends ---
    if not dry_run:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print(f"{C.RED}Error: OPENAI_API_KEY environment variable not set.{C.RESET}")
            sys.exit(1)

        configure_azure_openai(
            endpoint=endpoint,
            api_key=api_key,
            auth_mode=auth_mode,
        )
        set_optimizer_backend("openai_chat")
        set_target_backend("openai_chat")
        set_optimizer_deployment(optimizer_model)
        set_target_deployment(target_model)
        reset_token_tracker()

    banner("SkillOpt Demo: Optimizing a Copilot Studio Skill")
    if dry_run:
        print(f"\n  {C.BG_YELLOW}{C.BOLD} DRY RUN MODE {C.RESET} -- no API calls will be made")
    print(f"\n  {C.DIM}Using the real SkillOpt package (github.com/microsoft/SkillOpt){C.RESET}")
    print(f"  {C.DIM}Skill documents are trainable parameters for frozen LLM agents.{C.RESET}")

    section("Configuration")
    metric("Epochs", epochs, color=C.CYAN)
    metric("Batch size", batch_size, color=C.CYAN)
    metric("Textual learning rate (max edits/step)", learning_rate, color=C.CYAN)
    metric("Target model", target_model, color=C.CYAN)
    metric("Optimizer model", optimizer_model, color=C.CYAN)
    metric("Auth mode", auth_mode, color=C.CYAN)
    metric("Training tasks", len(training_tasks), color=C.CYAN)
    metric("Validation tasks", len(validation_tasks), color=C.CYAN)
    metric("Scoring dimensions", len(dimensions), color=C.CYAN)

    current_skill = skill_text
    best_skill = skill_text
    best_score = 0.0
    best_step = 0
    edit_count = 0

    section("Initial Skill Document")
    info(f"Length: {len(current_skill)} chars, hash: {skill_hash(current_skill)}")

    # --- Baseline scoring ---
    banner("Baseline Scoring", color=C.YELLOW)
    baseline_results = run_scoring_pass(current_skill, training_tasks, dimensions, dry_run=dry_run)
    for r in baseline_results:
        status = C.GREEN if r["overall"] >= 0.5 else C.RED
        print(f"\n  {C.DIM}Task {r['task_id']}:{C.RESET} {r['task_name']}")
        print(f"    {status}overall={r['overall']:.3f}{C.RESET}")
        for dim, score in r["scores"].items():
            reason = r["score_reasons"].get(dim, "")
            dim_color = C.GREEN if score >= 0.6 else (C.YELLOW if score >= 0.4 else C.RED)
            print(f"    {C.DIM}{dim}:{C.RESET} {dim_color}{score:.2f}{C.RESET}  {C.DIM}{reason[:60]}{C.RESET}")
        if r["gaps"]:
            print(f"    {C.RED}Gaps: {'; '.join(r['gaps'][:3])}{C.RESET}")

    baseline_avg = sum(r["overall"] for r in baseline_results) / len(baseline_results)
    best_score = baseline_avg
    print(f"\n  {C.BOLD}Baseline average: {C.YELLOW}{baseline_avg:.3f}{C.RESET}")

    # --- Optimization loop ---
    epoch_metrics = []
    global_step = 0

    for epoch in range(epochs):
        banner(f"Epoch {epoch + 1}/{epochs}", color=C.BLUE)

        tasks = training_tasks[:]
        batches = [tasks[i:i + batch_size] for i in range(0, len(tasks), batch_size)]
        epoch_train_scores = []

        for b_idx, batch in enumerate(batches):
            global_step += 1
            section(f"Epoch {epoch + 1} | Batch {b_idx + 1}/{len(batches)} (step {global_step})")

            # Step 1: Trajectory Collection + Scoring
            print(f"\n  {C.CYAN}{C.BOLD}Step 1: Trajectory Collection & Scoring{C.RESET}")
            batch_results = run_scoring_pass(current_skill, batch, dimensions, dry_run=dry_run)
            for r in batch_results:
                epoch_train_scores.append(r["overall"])
                status = C.GREEN if r["overall"] >= 0.5 else C.RED
                print(f"    {C.DIM}{r['task_id']}:{C.RESET} {r['task_name'][:40]:<40} {status}{r['overall']:.3f}{C.RESET}")
                if r["gaps"]:
                    print(f"       {C.DIM}gaps: {'; '.join(r['gaps'][:2])}{C.RESET}")

            # Step 2: Optimizer proposes patch using analyst_error template
            print(f"\n  {C.YELLOW}{C.BOLD}Step 2: Optimizer Proposes Edits (analyst_error template){C.RESET}")
            patch = propose_patch(current_skill, batch_results, learning_rate, dimensions, dry_run=dry_run)

            if patch is None or not patch.edits:
                info("No edits proposed (optimizer found no improvements)")
                continue

            print(f"  {C.DIM}Proposed {len(patch.edits)} edit(s):{C.RESET}")
            display_patch(patch)

            # Step 3: Validation Gating
            print(f"\n  {C.MAGENTA}{C.BOLD}Step 3: Validation Gating{C.RESET}")

            # Apply patch to candidate using SkillOpt's apply_patch_with_report
            info("Applying patch to candidate skill...")
            try:
                candidate_skill, report = apply_patch_with_report(current_skill, patch)
                info(f"Patch report: {report}")
            except Exception as e:
                fail(f"apply_patch_with_report failed: {e}")
                continue

            # Score validation set with CURRENT skill
            info("Scoring validation tasks with CURRENT skill...")
            val_before = run_scoring_pass(current_skill, validation_tasks, dimensions, dry_run=dry_run)
            avg_val_before = sum(r["overall"] for r in val_before) / len(val_before)

            # Score validation set with CANDIDATE skill
            info("Scoring validation tasks with CANDIDATE skill...")
            val_after = run_scoring_pass(candidate_skill, validation_tasks, dimensions, dry_run=dry_run)
            avg_val_after = sum(r["overall"] for r in val_after) / len(val_after)

            # Compute hard score for gate
            cand_hard = avg_val_after

            print(f"    Validation before: {C.YELLOW}{avg_val_before:.3f}{C.RESET}")
            print(f"    Validation after:  {C.YELLOW}{avg_val_after:.3f}{C.RESET}")
            print(f"    Delta:             {C.YELLOW}{avg_val_after - avg_val_before:+.3f}{C.RESET}")

            # Use SkillOpt's evaluate_gate
            gate_result: GateResult = evaluate_gate(
                candidate_skill=candidate_skill,
                cand_hard=cand_hard,
                current_skill=current_skill,
                current_score=avg_val_before,
                best_skill=best_skill,
                best_score=best_score,
                best_step=best_step,
                global_step=global_step,
                metric="hard",
            )

            print(f"    {C.DIM}Gate action: {gate_result.action}{C.RESET}")

            if gate_result.action in ("accept_new_best", "accept"):
                color = C.BG_GREEN
                label = "ACCEPTED"
                if gate_result.action == "accept_new_best":
                    label = "ACCEPTED (NEW BEST)"
                    best_skill = candidate_skill
                    best_score = cand_hard
                    best_step = global_step
                print(f"    {color}{C.BOLD} GATE: {label} {C.RESET}")
                current_skill = candidate_skill
                edit_count += len(patch.edits)
                info(f"Skill doc: {len(current_skill)} chars, hash: {skill_hash(current_skill)}")
            else:
                print(f"    {C.BG_RED}{C.BOLD} GATE: REJECTED {C.RESET}")
                info("Edits discarded; skill unchanged this step")

        # Epoch summary
        avg_train = sum(epoch_train_scores) / len(epoch_train_scores) if epoch_train_scores else 0
        epoch_metrics.append({
            "epoch": epoch + 1,
            "avg_train_score": round(avg_train, 3),
            "best_val_score": round(best_score, 3),
            "skill_length": len(current_skill),
            "total_edits": edit_count,
        })

        section(f"Epoch {epoch + 1} Summary")
        metric("Avg training score", avg_train)
        metric("Best validation score", best_score)
        metric("Skill document length", f"{len(current_skill)} chars")
        metric("Total edits applied", edit_count)
        print(f"  {C.DIM}Progress: {C.RESET}{progress_bar(min(1.0, best_score))}")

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
    metric("Total edits applied", edit_count)
    metric("Final skill length", f"{len(current_skill)} chars (was {len(skill_text)})")
    metric("Best skill hash", skill_hash(best_skill))

    # Token usage from SkillOpt's tracker
    section("Token Usage (SkillOpt Telemetry)")
    if not dry_run:
        token_summary = get_token_summary()
        for key, val in token_summary.items():
            metric(str(key), str(val), color=C.CYAN)
    else:
        info("No token data in dry-run mode")

    # Write the optimized skill
    output_path = base_dir / "best_skill.md"
    output_path.write_text(best_skill, encoding="utf-8")
    ok(f"Optimized skill written to: {output_path}")

    section("Skill Document Sections")
    for heading in best_skill.split("\n"):
        if heading.strip().startswith("##"):
            print(f"    {C.CYAN}{heading.strip()}{C.RESET}")

    banner("Demo complete. Compare initial_skill.md vs best_skill.md to see the evolution.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkillOpt Demo using the real SkillOpt package")
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen without API calls")
    args = parser.parse_args()
    run_demo(dry_run=args.dry_run)
