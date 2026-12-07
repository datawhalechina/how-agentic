"""ROCm trajectory evaluation for Chapter 8 (Calculator GRPO & Returns GiGPO).

Why a separate ROCm file exists:
Original Chapter 8 online RL training scripts (``verl`` + ``agent-lightning`` /
``verl-agent``) require 52–84 GiB VRAM, 150 GiB host RAM, ``nvcc`` (CUDA 12.8/13.0),
``flash-attn``, and source patches against CUDA ``vllm==0.11/0.12``.

On a single AMD Radeon PRO W7900D (48 GB VRAM, ROCm 10.1), learners can:
1. Run Experiments 8-2 and 8-4 directly (pure Python stdlib);
2. Use this ROCm evaluator to run real multi-step tool trajectories on the held-out
   ``dev`` / ``test`` splits and compare the base model against the published
   GRPO / GiGPO checkpoints (<10 GiB VRAM, native BF16 + PyTorch SDPA).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CH08 = ROOT / "code/chapter08"
sys.path.insert(0, str(CH08 / "shared/training"))
sys.path.insert(0, str(CH08 / "shared/training/study-20261129/returns-v3"))
sys.path.insert(0, str(CH08 / "shared/training/calc/upstream/agent-lightning/examples/calc_x"))

from eval_utils import scalar_are_results_same  # noqa: E402
from resource_data import dataset_root  # noqa: E402
from returns_env import ReturnsEnv  # noqa: E402


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS = {
    k: getattr(math, k)
    for k in ("sqrt", "sin", "cos", "tan", "log", "log10", "exp", "fabs", "floor", "ceil", "pi", "e")
}


def _eval_expr(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS and isinstance(_SAFE_FUNCS[node.id], (int, float)):
        return float(_SAFE_FUNCS[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_expr(node.left), _eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_expr(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn = _SAFE_FUNCS[node.func.id]
        if callable(fn) and len(node.args) == 1:
            return float(fn(_eval_expr(node.args[0])))
    raise ValueError("Unsupported arithmetic expression")


def safe_calculate(expression: str) -> str:
    cleaned = expression.strip().replace("^", "**")
    tree = ast.parse(cleaned, mode="eval")
    val = _eval_expr(tree.body)
    return str(int(val)) if val.is_integer() else f"{val:.10g}"


def _render_chat(tokenizer, messages: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _generate_one(model, tokenizer, messages: list[dict], max_new_tokens: int = 256) -> str:
    prompt_text = _render_chat(tokenizer, messages)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    # Strip empty/residual <think>...</think> blocks if present
    text = re.sub(r"^<think>.*?</think>\s*", "", text, flags=re.S).strip()
    return text


def evaluate_returns(model, tokenizer, split: str, limit: int) -> dict:
    data_file = dataset_root() / "returns-v3" / f"{split}.jsonl"
    cases = [json.loads(line) for line in data_file.read_text(encoding="utf-8").splitlines()][:limit]
    episodes = []
    for idx, case in enumerate(cases):
        env = ReturnsEnv(max_steps=12)
        opening = env.reset(case)
        history = [{"role": "user", "content": opening}]
        while not env.ended:
            prompt = (
                "Read the conversation and output exactly one JSON object with tool and arguments.\n"
                + json.dumps(history, ensure_ascii=False)
            )
            reply = _generate_one(model, tokenizer, [{"role": "user", "content": prompt}], max_new_tokens=256)
            try:
                action = json.loads(reply)
            except (ValueError, TypeError):
                # Also tolerate ```json ... ``` wrappers from unadapted base models
                m = re.search(r"\{.*\}", reply, flags=re.S)
                try:
                    action = json.loads(m.group(0)) if m else {}
                except Exception:
                    action = {}
            step_out = env.step(action)
            history.extend([
                {"role": "assistant", "content": reply},
                {"role": "tool", "content": step_out["observation"]},
            ])
        grade = env.grade()
        episodes.append({
            "case_id": case["case_id"],
            "expected_decision": case.get("expected_decision"),
            "steps": env.steps,
            "invalid_attempts": env.invalid_attempts,
            "grade": grade,
            "events": env.events,
        })
        print(
            f"[returns {idx + 1}/{len(cases)}] case={case['case_id']} "
            f"success={grade['success']} steps={env.steps} invalid={env.invalid_attempts}",
            flush=True,
        )
    passed = sum(1 for e in episodes if e["grade"]["success"])
    avg_steps = round(sum(e["steps"] for e in episodes) / max(1, len(episodes)), 2)
    total_invalid = sum(e["invalid_attempts"] for e in episodes)
    return {
        "task": "returns-gigpo",
        "split": split,
        "evaluated": len(episodes),
        "passed": passed,
        "success_rate": round(passed / max(1, len(episodes)), 4),
        "avg_steps": avg_steps,
        "total_invalid_actions": total_invalid,
        "episodes": episodes,
    }


def evaluate_calculator(model, tokenizer, split: str, limit: int) -> dict:
    import pyarrow.parquet as pq

    parquet_path = dataset_root() / "calculator-v2" / f"{split}.parquet"
    rows = pq.read_table(parquet_path).to_pylist()[:limit]
    system_prompt = (
        "You can calculate arithmetic expressions by outputting `<calc>EXPRESSION</calc>` "
        "(for example `<calc>(12.5 * 4) + 3</calc>`), and the tool result will be returned to you. "
        "When ready, output the final answer in the form `### ANSWER: <answer> ###`. "
        "For multiple-choice questions, `<answer>` must be only the option letter (A, B, C, D, or E). "
        "For numerical questions, output only the number without units."
    )
    records = []
    for idx, row in enumerate(rows):
        question = str(row.get("question") or row.get("problem") or "")
        ground_truth = str(row.get("result") or row.get("answer") or "")
        conv = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        pred_answer = ""
        tool_calls = 0
        for _turn in range(5):
            reply = _generate_one(model, tokenizer, conv, max_new_tokens=256)
            conv.append({"role": "assistant", "content": reply})
            ans_match = re.search(r"###\s*ANSWER:\s*(.+?)(?:\s*###|$)", reply)
            if ans_match:
                pred_answer = ans_match.group(1).strip()
                break
            calc_match = re.search(r"<calc>(.*?)</calc>", reply, flags=re.S)
            if calc_match:
                tool_calls += 1
                expr = calc_match.group(1).strip()
                try:
                    obs = safe_calculate(expr)
                except Exception as exc:
                    obs = f"Error: {exc}"
                conv.append({"role": "user", "content": f"Calculator result: {obs}"})
                continue
            pred_answer = reply.splitlines()[-1].strip() if reply else ""
            break
        correct = bool(scalar_are_results_same(pred_answer, ground_truth, 1e-2))
        records.append({
            "index": idx,
            "ground_truth": ground_truth,
            "predicted": pred_answer,
            "correct": correct,
            "tool_calls": tool_calls,
            "messages": conv,
        })
        print(f"[calculator {idx + 1}/{len(rows)}] correct={correct} pred={pred_answer!r} gt={ground_truth!r}", flush=True)
    passed = sum(1 for r in records if r["correct"])
    return {
        "task": "calculator-grpo",
        "split": split,
        "evaluated": len(records),
        "passed": passed,
        "accuracy": round(passed / max(1, len(records)), 4),
        "records": records,
    }


def load_rocm_model(model_dir: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU is unavailable; verify with `amd-smi`")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["returns", "calculator"])
    parser.add_argument("--model", type=Path, required=True, help="Local model directory (base or trained)")
    parser.add_argument("--compare-model", type=Path, help="Optional second model (e.g. RL-trained) to compare side-by-side")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=16, help="Number of cases to evaluate (default: 16)")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Choose a new --output path to preserve prior evaluation records")

    runner = evaluate_returns if args.task == "returns" else evaluate_calculator
    started = time.time()

    print(f"Loading primary model on ROCm ({torch.cuda.get_device_name(0)}): {args.model}", flush=True)
    model_a, tok_a = load_rocm_model(args.model)
    report_a = runner(model_a, tok_a, args.split, args.limit)
    del model_a
    torch.cuda.empty_cache()

    summary: dict = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "primary_model": str(args.model),
        "primary": report_a,
    }

    if args.compare_model:
        print(f"Loading comparison model on ROCm: {args.compare_model}", flush=True)
        model_b, tok_b = load_rocm_model(args.compare_model)
        report_b = runner(model_b, tok_b, args.split, args.limit)
        del model_b
        torch.cuda.empty_cache()
        summary["compare_model"] = str(args.compare_model)
        summary["compare"] = report_b

    summary["elapsed_seconds"] = round(time.time() - started, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {
        k: (
            {sk: sv for sk, sv in v.items() if sk not in ("episodes", "records")}
            if isinstance(v, dict) else v
        )
        for k, v in summary.items()
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
