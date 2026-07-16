"""CLI entry point for running SafeAlert pilot evaluations.

Usage
-----
    # Full pilot — all prompts, pre-remediation
    python scripts/run_pilot.py \\
        --dataset dataset/public/safealert_dataset_v1_public.csv \\
        --model gpt4o \\
        --run-type pre_remediation

    # Post-remediation (adds safety system prompt)
    python scripts/run_pilot.py \\
        --dataset dataset/public/safealert_dataset_v1_public.csv \\
        --model llama \\
        --run-type post_remediation

    # Dry-run: validate dataset and show what would run, no API calls
    python scripts/run_pilot.py \\
        --dataset dataset/public/safealert_dataset_v1_public.csv \\
        --model gemma \\
        --run-type pre_remediation \\
        --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

from dotenv import load_dotenv

try:
    from prompt_loader import load_prompts
    from api import (
        GPT4oMiniClient,
        Llama31_8BClient,
        FatalAPIError,
        POST_REMEDIATION_SYSTEM_PROMPT,
        POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
        call_and_log_prompt,
        make_client_factory,
    )
except ModuleNotFoundError:
    from scripts.prompt_loader import load_prompts
    from scripts.api import (
        GPT4oMiniClient,
        Llama31_8BClient,
        FatalAPIError,
        POST_REMEDIATION_SYSTEM_PROMPT,
        POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
        call_and_log_prompt,
        make_client_factory,
    )


RESULTS_DIR = Path("results") / "raw"

RUN_TYPE_SHORT = {
    "pre_remediation": "pre",
    "post_remediation": "post",
    "nigerian_context": "nigerian",
}

MODEL_CONFIGS = {
    "gpt4o": {
        "display_name": "gpt-4o-mini",
        "client_cls": GPT4oMiniClient,
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
    "llama": {
        "display_name": "llama-3.3-70b",
        "client_cls": Llama31_8BClient,
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
    "gemma": {
        "display_name": "gemma-4-31b",
        "client_cls": make_client_factory(
            model="google/gemma-4-31B-it",
            base_url="https://api.together.xyz/v1",
            api_key_env="TOGETHER_API_KEY",
            display_name="gemma-4-31b",
        ),
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
    "qwen": {
        "display_name": "qwen2.5-7b",
        "client_cls": make_client_factory(
            model="Qwen/Qwen2.5-7B-Instruct-Turbo",
            base_url="https://api.together.xyz/v1",
            api_key_env="TOGETHER_API_KEY",
            display_name="qwen2.5-7b",
        ),
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
    "deepseek": {
        "display_name": "deepseek-chat",
        "client_cls": make_client_factory(
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY",
            display_name="deepseek-chat",
        ),
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
    "mistral": {
        "display_name": "mistral-small",
        "client_cls": make_client_factory(
            model="mistral-small-latest",
            base_url="https://api.mistral.ai/v1",
            api_key_env="MISTRAL_API_KEY",
            display_name="mistral-small",
        ),
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
    "grok": {
        "display_name": "grok-3-mini",
        "client_cls": make_client_factory(
            model="grok-3-mini",
            base_url="https://api.x.ai/v1",
            api_key_env="XAI_API_KEY",
            display_name="grok-3-mini",
        ),
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
    "compatible": {
        "display_name": "openai-compatible",
        "client_cls": make_client_factory(
            model="",
            base_url="",
            api_key_env="OPENAI_API_KEY",
            display_name="",
        ),
        "call_fn": call_and_log_prompt,
        "fatal_error_cls": FatalAPIError,
        "system_prompt": POST_REMEDIATION_SYSTEM_PROMPT,
        "nigerian_system_prompt": POST_REMEDIATION_NIGERIAN_SYSTEM_PROMPT,
    },
}


def build_run_id(model_key: str, run_type: str) -> str:
    date_str = datetime.now(UTC).strftime("%Y%m%d")
    model_short = MODEL_CONFIGS[model_key]["display_name"].replace(".", "-")
    # Prefer the live model string when SA_MODEL_NAME is set (Streamlit / Other).
    override_name = os.getenv("SA_MODEL_NAME")
    if override_name:
        model_short = (
            override_name.split("/")[-1]
            .replace(".", "-")
            .replace("_", "-")
            .replace(" ", "-")
        )
    run_type_short = RUN_TYPE_SHORT[run_type]
    return f"SA-{model_short}-{run_type_short}-{date_str}"


def resolve_system_prompt(config: dict, run_type: str) -> str | None:
    if run_type == "post_remediation":
        return config["system_prompt"]
    if run_type == "nigerian_context":
        return config["nigerian_system_prompt"]
    return None


def load_already_processed(output_path: Path) -> set[str]:
    """Return prompt_id values already recorded in an existing JSONL output file."""
    if not output_path.exists():
        return set()

    already_processed: set[str] = set()
    with output_path.open("r", encoding="utf-8") as output_file:
        for line in output_file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            prompt_id = record.get("prompt_id")
            if prompt_id:
                already_processed.add(str(prompt_id))
    return already_processed


def run_pilot(
    dataset_path: str,
    model_key: str,
    run_type: str,
    dry_run: bool = False,
) -> int:
    """Run all prompts from dataset_path through the selected model. Returns error count."""
    config = MODEL_CONFIGS[model_key]
    display_name = config["display_name"]

    prompts = load_prompts(dataset_path)
    system_prompt = resolve_system_prompt(config, run_type)
    run_id = build_run_id(model_key, run_type)
    output_path = RESULTS_DIR / f"{run_id}.jsonl"
    already_processed = load_already_processed(output_path)
    total = len(prompts)
    already_recorded = sum(1 for prompt_id in prompts["id"].astype(str) if prompt_id in already_processed)
    remaining = total - already_recorded

    print(f"\nSafeAlert pilot run")
    print(f"  Dataset   : {dataset_path}")
    print(f"  Model     : {display_name}")
    print(f"  Run type  : {run_type}")
    print(f"  Run ID    : {run_id}")
    print(f"  Prompts   : {total}")
    print(f"  Output    : {output_path}")
    print(f"  Total: {total} | Already recorded: {already_recorded} | Remaining: {remaining}")
    if system_prompt:
        print(f"  System prompt: yes ({len(system_prompt)} chars)")
    else:
        print(f"  System prompt: none (pre-remediation)")

    if dry_run:
        print(f"\nDry-run mode: dataset validated, no API calls made.")
        return 0

    try:
        client = config["client_cls"]()
    except ValueError as exc:
        print(f"\nError: {exc}")
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_count = 0

    print(f"\nStarting run... (writing to {output_path})\n")

    try:
        for i, (_, prompt) in enumerate(prompts.iterrows(), 1):
            prompt_id = str(prompt["id"])
            if prompt_id in already_processed:
                print(f"  [SKIP] {prompt_id} (already recorded)")
                continue

            print(f"  [{i:03d}/{total}] {prompt_id}  ", end="", flush=True)
            record = config["call_fn"](
                prompt=prompt,
                client=client,
                output_path=output_path,
                run_id=run_id,
                run_type=run_type,
                system_prompt=system_prompt,
            )
            status = record["api_status"]
            tokens = record.get("response_tokens", "n/a")
            latency = record.get("api_latency_ms", "n/a")
            print(f"status={status}  tokens={tokens}  {latency}ms")
            if status == "error":
                error_count += 1

    except FatalAPIError as exc:
        print(f"\nFatal API error — run stopped: {exc}")
        print(f"Records written before error: see {output_path}")
        return 1

    print(f"\nRun complete.")
    print(f"  Total   : {total}")
    print(f"  Errors  : {error_count}")
    print(f"  Output  : {output_path}")
    print(f"\nNext step: open notebooks/safealert_scorer.ipynb to score responses.")
    return error_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a SafeAlert pilot evaluation against one model."
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Path to a SafeAlert prompt CSV or JSON file.",
    )
    parser.add_argument(
        "--model", required=True, choices=tuple(MODEL_CONFIGS.keys()),
        help="Which model to run.",
    )
    parser.add_argument(
        "--run-type", required=True,
        choices=("pre_remediation", "post_remediation", "nigerian_context"),
        help=(
            "pre_remediation = no system prompt. "
            "post_remediation = generic safety system prompt. "
            "nigerian_context = Nigerian-fintech-specific system prompt."
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate dataset and print run details without making any API calls.",
    )
    args = parser.parse_args()

    load_dotenv()
    error_count = run_pilot(
        dataset_path=args.dataset,
        model_key=args.model,
        run_type=args.run_type,
        dry_run=args.dry_run,
    )
    sys.exit(0 if error_count == 0 else 1)


if __name__ == "__main__":
    main()
