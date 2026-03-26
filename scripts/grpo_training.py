#!/usr/bin/env python3
"""
Budget-Aware Active Reader — GRPO Reinforcement Learning Training Script

Continues training from the SFT-trained model using Group Relative Policy
Optimization (GRPO). Unlike SFT, the model is NOT given oracle answers,
it must generate its own reading strategies and is graded by reward functions.

This script imports the reward function from compute_reward.py and passes it to GRPOTrainer.

Usage:
    python grpo_training.py \\
        --sft_model_path s2277161/active-reader-sft-v1 \\
        --data_path hotpot_train_v1.1.json \\
        --output_dir ./grpo_checkpoints \\
        --adapter_dir ./grpo-adapters

HotpotQA training set:
    wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json
"""

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64000


# =====================================
# System Prompt (same as SFT training)
# =====================================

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


# =====================================
# Reward Function
# =====================================
try:
    from compute_reward import compute_reward as _external_reward
    REWARD_SOURCE = "compute_reward.py"
except ImportError:
    _external_reward = None
    REWARD_SOURCE = "placeholder (compute_reward.py not found)"

EFFICIENCY_WEIGHT = 0.3  # set by main() from --efficiency_weight arg

def _parse_completion(completion):
    """Extract predicted answer and chunks read from a model completion string."""
    # GRPOTrainer may pass completions as list of message dicts or plain strings
    if isinstance(completion, list):
        text = " ".join(m["content"] if isinstance(m, dict) else str(m) for m in completion)
    else:
        text = completion

    # Extract ANSWER: text
    match = re.search(r"ANSWER:\s*(.+?)(?:\n|$|<\|eot_id\|>)", text)
    predicted_answer = match.group(1).strip() if match else ""

    # Extract READ_<i> indices
    chunks_read = [int(m) for m in re.findall(r"READ_(\d+)", text)]

    return predicted_answer, chunks_read


def grpo_reward_wrapper(completions, gold_answer, **_kwargs):
    """
    Wrapper that adapts the compute_reward function to the GRPOTrainer interface.

    GRPOTrainer calls this with:
      - completions: list of B*G generated strings
      - gold_answer: list of B*G gold answer strings (each repeated G times)
    Must return list of B*G floats.
    """
    rewards = []
    for completion, gold in zip(completions, gold_answer):
        predicted_answer, chunks_read = _parse_completion(completion)
        result = _external_reward(
            gold_answer=gold,
            predicted_answer=predicted_answer,
            chunks_read=chunks_read,
            total_chunks=10,
            efficiency_weight=EFFICIENCY_WEIGHT,
        )
        rewards.append(result["reward"])
    return rewards


def _placeholder_reward(_prompts, completions, _gold_answer, **_kwargs):
    """
    Placeholder used when compute_reward.py is not available.
    +0.5 for producing an ANSWER, -0.05 per READ action.
    """
    rewards = []
    for completion in completions:
        num_reads = len(re.findall(r"READ_\d+", completion))
        has_answer = bool(re.search(r"ANSWER:\s*\S", completion))
        reward = (0.5 if has_answer else 0.0) - 0.05 * num_reads
        rewards.append(reward)
    return rewards


def get_reward_funcs():
    if _external_reward is not None:
        return [grpo_reward_wrapper]
    return [_placeholder_reward]


# =====================================
# Data Loading & Formatting
# =====================================
def hotpot_entry_to_prompt(entry):
    """
    Convert a raw HotpotQA entry into the GRPO prompt format.

    Each context paragraph (title + sentences) becomes one chunk in the menu.
    The 'gist' shown in the menu is just the first sentence, the model must
    READ the chunk to see the full content.

    Returns a dict with:
      - 'prompt':      list of messages (system + user), no assistant turn
      - 'gold_answer': the correct answer string
      - 'gold_chunks': list of chunk indices that contain supporting facts
    """
    chunks = []
    for idx, (title, sentences) in enumerate(entry["context"]):
        gist = sentences[0].strip() if sentences else ""
        chunks.append({"idx": idx, "title": title, "gist": gist})

    menu_text = "\n".join(
        f"[Chunk {c['idx']}] {c['title']}: {c['gist']}" for c in chunks
    )

    user_content = f"Question: {entry['question']}\n\nAvailable chunks:\n{menu_text}"

    # Find which chunk indices correspond to supporting fact paragraphs
    gold_titles = {sf[0] for sf in entry.get("supporting_facts", [])}
    gold_chunk_indices = [
        idx for idx, (title, _) in enumerate(entry["context"])
        if title in gold_titles
    ]

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "gold_answer": entry["answer"],
        "gold_chunks": gold_chunk_indices,
    }


def load_hotpotqa(data_path, max_samples=None, seed=42):
    """Load raw HotpotQA JSON and convert to GRPO prompt format."""
    print(f"\nLoading HotpotQA from: {data_path}")
    with open(data_path) as f:
        raw_data = json.load(f)

    print(f"Loaded {len(raw_data)} HotpotQA entries")

    if max_samples and max_samples < len(raw_data):
        random.seed(seed)
        raw_data = random.sample(raw_data, max_samples)
        print(f"Using random subset of {len(raw_data)} entries")

    dataset_list = [hotpot_entry_to_prompt(e) for e in raw_data]
    print(f"Formatted {len(dataset_list)} prompts for GRPO")
    return dataset_list


# =====================================
# Main
# =====================================

def main():
    parser = argparse.ArgumentParser(description="GRPO RL Training for Active Reader")
    parser.add_argument("--sft_model_path", type=str, default="s2277161/active-reader-sft-v1",
                        help="HuggingFace Hub path or local dir of the SFT adapters to start from")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to raw HotpotQA training JSON (hotpot_train_v1.1.json)")
    parser.add_argument("--output_dir", type=str, default="./grpo_checkpoints",
                        help="Directory to save GRPO training checkpoints")
    parser.add_argument("--adapter_dir", type=str, default="./grpo-adapters",
                        help="Directory to save final GRPO LoRA adapters")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Use a random subset of N examples (useful for quick tests)")
    parser.add_argument("--num_generations", type=int, default=4,
                        help="Number of completions to generate per prompt (group size for GRPO). "
                             "Higher = more stable gradient but more VRAM. Default: 4")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Number of training epochs (default: 1)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Per-device train batch size. Keep low (1-2) — "
                             "each example generates num_generations completions. Default: 1")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--lr", type=float, default=5e-6,
                        help="Learning rate — keep much lower than SFT (default: 5e-6)")
    parser.add_argument("--max_completion_length", type=int, default=512,
                        help="Max tokens for each generated completion (default: 512)")
    parser.add_argument("--beta", type=float, default=0.1,
                        help="KL penalty weight — prevents drifting too far from SFT policy. Default: 0.1")
    parser.add_argument("--push_to_hub", type=str, default=None,
                        help="HuggingFace repo to push final adapters (e.g. s2277161/active-reader-grpo-v1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--efficiency_weight", type=float, default=0.3,
                        help="Weight for efficiency penalty in reward function")

    args = parser.parse_args()

    global EFFICIENCY_WEIGHT
    EFFICIENCY_WEIGHT = args.efficiency_weight

    # GPU Check
    assert torch.cuda.is_available(), "No GPU found, GRPO requires a GPU"
    print(f"GPU:  {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"\nReward source: {REWARD_SOURCE}")

    # Patch Unsloth for GRPO, then load SFT model
    from unsloth import FastLanguageModel, PatchFastRL
    from unsloth.chat_templates import get_chat_template

    PatchFastRL("GRPO", FastLanguageModel)

    print(f"\nLoading SFT model from: {args.sft_model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.sft_model_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        device_map="cuda:0",
    )

    # Apply LoRA for continued training (same config as SFT)
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Load & Format HotpotQA Training Set
    dataset_list = load_hotpotqa(args.data_path, max_samples=args.max_samples, seed=args.seed)

    from datasets import Dataset
    dataset = Dataset.from_list(dataset_list)
    print(f"Dataset ready: {len(dataset)} examples")

    # GRPO Training
    from trl import GRPOConfig, GRPOTrainer

    reward_funcs = get_reward_funcs()

    total_steps = (len(dataset) * args.epochs) // (args.batch_size * args.grad_accum)
    completions_per_step = args.batch_size * args.grad_accum * args.num_generations
    print(f"\nGRPO training config:")
    print(f"  Starting from:         {args.sft_model_path}")
    print(f"  Batch x accum x gens:  {args.batch_size} x {args.grad_accum} x {args.num_generations} = {completions_per_step} completions/step")
    print(f"  Learning rate:         {args.lr}")
    print(f"  KL beta:               {args.beta}")
    print(f"  Max completion length: {args.max_completion_length}")
    print(f"  Estimated total steps: {total_steps}")
    print(f"  Reward functions:      {[f.__name__ for f in reward_funcs]}")
    print(f"  Output dir:            {args.output_dir}")

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_prompt_length=1024,
        learning_rate=args.lr,
        beta=args.beta,
        temperature=0.8,            # higher than inference to encourage exploration
        max_grad_norm=0.1,          # clip gradients to prevent loss spikes
        lr_scheduler_type="cosine", # smoother LR decay than default linear
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        optim="adamw_8bit",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        seed=args.seed,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset,
    )

    print("\nStarting GRPO training...")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    print(f"\nGRPO training complete")
    print(f"Total steps: {train_result.global_step}")

    # Save Adapters
    os.makedirs(args.adapter_dir, exist_ok=True)
    print(f"\nSaving GRPO adapters to: {args.adapter_dir}")
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)

    total_size = sum(
        os.path.getsize(os.path.join(args.adapter_dir, f))
        for f in os.listdir(args.adapter_dir)
    )
    print(f"Adapter size: {total_size / 1e6:.1f} MB")

    if args.push_to_hub:
        print(f"\nPushing to HuggingFace Hub: {args.push_to_hub}")
        model.push_to_hub(args.push_to_hub, private=True)
        tokenizer.push_to_hub(args.push_to_hub, private=True)
        print("Done!")

    print("\nAll done! Run run_inference.py with --model_path", args.adapter_dir,
          "to generate predictions.json for evaluation.")


if __name__ == "__main__":
    main()
