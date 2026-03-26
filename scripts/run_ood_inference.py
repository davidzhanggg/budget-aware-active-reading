#!/usr/bin/env python3
"""
run_ood_inference.py

Runs the active reader model on OOD datasets (MuSiQue, 2WikiMultiHopQA).

Usage:
    python run_ood_inference.py --adapter s2277161/active-reader-grpo-ew0.05 \
        --data musique_ood_test.json --output predictions_musique.json --limit 500

    python run_ood_inference.py --adapter s2277161/active-reader-grpo-ew0.05 \
        --data 2wiki_ood_test.json --output predictions_2wiki.json --limit 500
"""

import argparse
import json
import re
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, default="s2277161/active-reader-grpo-ew0.05",
                        help="HuggingFace repo or local path to GRPO adapter")
    parser.add_argument("--base_model", type=str, default="unsloth/llama-3-8B-bnb-4bit")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to OOD JSON file (musique_ood_test.json or 2wiki_ood_test.json)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output predictions JSON file")
    parser.add_argument("--limit", type=int, default=500,
                        help="Number of examples to evaluate (default: 500)")
    parser.add_argument("--max_steps", type=int, default=15,
                        help="Max reading steps per question")
    parser.add_argument("--max_new_tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.3)
    return parser.parse_args()


def load_model(base_model_name, adapter_path):
    print(f"Loading base model: {base_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(load_in_4bit=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="cuda:0",
    )
    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


SYSTEM_PROMPT = (
    "You are an Active Reader agent. You are given a question and a menu of "
    "document chunks (title + first sentence). You have a limited token budget.\n\n"
    "Your actions:\n"
    "- READ_<i>: Read the full content of chunk i (costs tokens)\n"
    "- THINK: Reason about what you have read so far\n"
    "- ANSWER: <your answer>: Provide your final answer and stop\n\n"
    "Be efficient: only read chunks that are likely relevant to the question. "
    "Read as few chunks as possible while still answering correctly."
)


def build_prompt(question, menu, chunks_read, observations):
    """Build the active reader prompt matching the SFT/GRPO training format."""
    menu_str = "\n".join(
        f"[Chunk {item['idx']}] {item['title']}: {item['gist']}"
        for item in menu
    )

    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"Question: {question}\n\n"
        f"Available chunks:\n{menu_str}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )

    # Append reading history
    for obs in observations:
        prompt += obs + "\n"

    return prompt


def generate_action(model, tokenizer, prompt, max_new_tokens, temperature, device="cuda"):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False
    )

    for line in generated.split("\n"):
        line = line.strip()
        if "ANSWER:" in line:
            match = re.search(r"ANSWER:\s*([^<\n]*)", line, re.IGNORECASE)
            if match:
                return f"ANSWER: {match.group(1).strip()}"
        if "READ_" in line:
            match = re.search(r"READ_(\d+)", line)
            if match:
                return f"READ_{match.group(1)}"
        if "THINK" in line:
            return "THINK"

    return "GAVE_UP"


def run_episode(model, tokenizer, trace, max_steps, max_new_tokens, temperature):
    question = trace["question"]
    answer = trace["answer"]
    menu = trace["menu"]
    total_chunks = len(menu)

    chunks_read = []
    observations = []
    predicted_answer = ""

    for step in range(max_steps):
        prompt = build_prompt(question, menu, chunks_read, observations)
        action = generate_action(model, tokenizer, prompt, max_new_tokens, temperature)

        if action.startswith("ANSWER:"):
            predicted_answer = action[len("ANSWER:"):].strip()
            break
        elif action.startswith("READ_"):
            idx = int(action.split("_")[1])
            if 0 <= idx < total_chunks and idx not in chunks_read:
                chunks_read.append(idx)
                chunk = next((c for c in menu if c["idx"] == idx), None)
                if chunk:
                    observations.append(f"READ_{idx}\n[Content of Chunk {idx}]: {chunk['full_text']}")
        elif action == "THINK":
            observations.append("THINK")
        else:
            break

    return {
        "qid": trace["qid"],
        "question": question,
        "predicted": predicted_answer,
        "correct_answer": answer,
        "chunks_read": chunks_read,
        "num_chunks_read": len(chunks_read),
        "total_chunks": total_chunks,
    }


def main():
    args = parse_args()

    print(f"Data     : {args.data}")
    print(f"Adapter  : {args.adapter}")
    print(f"Output   : {args.output}")
    print(f"Limit    : {args.limit}")

    with open(args.data) as f:
        data = json.load(f)
    traces = data["traces"] if "traces" in data else data
    traces = traces[:args.limit]
    print(f"Loaded {len(traces)} traces.")

    model, tokenizer = load_model(args.base_model, args.adapter)

    results = []
    errors = 0
    for trace in tqdm(traces, desc="Inference"):
        try:
            result = run_episode(
                model, tokenizer, trace,
                args.max_steps, args.max_new_tokens, args.temperature
            )
            results.append(result)
        except Exception as e:
            errors += 1
            continue

    avg_chunks = sum(r["num_chunks_read"] for r in results) / len(results) if results else 0

    output = {
        "metrics": {
            "num_total": len(results),
            "avg_chunks_read": avg_chunks,
            "errors": errors,
        },
        "results": results,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nFinished | avg chunks: {avg_chunks:.2f} | errors: {errors}")
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
