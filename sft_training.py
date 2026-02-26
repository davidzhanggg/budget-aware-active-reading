#!/usr/bin/env python3
"""
Budget-Aware Active Reader — SFT Training Script (Cluster Version)

Equivalent to sft_training.ipynb but as a Python script
for running on Edinburgh's MLP teaching cluster via Slurm.

Usage:
    python sft_training.py --data_path /path/to/colab_oracle_traces_V2.json
    python sft_training.py --data_path traces.json --max_samples 20000  # subset
    python sft_training.py --resume  # resume from last checkpoint
"""

import argparse
import json
import os
import random
import zipfile

import torch


def main():
    parser = argparse.ArgumentParser(description="SFT Training for Active Reader")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to Oracle Traces JSON or ZIP file")
    parser.add_argument("--output_dir", type=str, default="./checkpoints",
                        help="Directory to save checkpoints and final adapters")
    parser.add_argument("--adapter_dir", type=str, default="./active-reader-adapters",
                        help="Directory to save final LoRA adapters")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Use a random subset of N traces (default: use all)")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Number of training epochs (default: 1)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Per-device batch size (default: 4, increase on A6000)")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate (default: 2e-4)")
    parser.add_argument("--max_seq_length", type=int, default=2048,
                        help="Maximum sequence length (default: 2048)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint in output_dir")
    parser.add_argument("--push_to_hub", type=str, default=None,
                        help="HuggingFace repo to push adapters (e.g. user/repo)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ================================================================
    # GPU Check
    # ================================================================
    assert torch.cuda.is_available(), "No GPU found"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ================================================================
    # Load Model + QLoRA
    # ================================================================
    from unsloth import FastLanguageModel

    MAX_SEQ_LENGTH = 2048

    print("\nLoading Llama-3-8B-Instruct with QLoRA")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/llama-3-8B-bnb-4bit",
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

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

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # ================================================================
    # Load Dataset
    # ================================================================
    print(f"\nLoading data from: {args.data_path}")

    if args.data_path.endswith(".zip"):
        with zipfile.ZipFile(args.data_path, "r") as z:
            with z.open(z.namelist()[0]) as f:
                data = json.load(f)
    else:
        with open(args.data_path) as f:
            data = json.load(f)

    traces = data["traces"] if "traces" in data else data
    print(f"Loaded {len(traces)} Oracle Traces")

    if args.max_samples and args.max_samples < len(traces):
        random.seed(args.seed)
        traces = random.sample(traces, args.max_samples)
        print(f"Using random subset of {len(traces)} traces")

    # ================================================================
    # Build Chat Dataset
    # ================================================================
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

    def format_trace(item):
        parts = []
        for idx in item["gold_chunks"]:
            chunk = next(c for c in item["menu"] if c["idx"] == idx)
            parts.append(f"READ_{idx}")
            parts.append(f"[Content of Chunk {idx}]: {chunk['full_text']}")
        parts.append("THINK")
        parts.append("Based on the retrieved chunks, I can determine the answer to the question.")
        parts.append(f"ANSWER: {item['answer']}")
        return "\n".join(parts)

    def build_chat_dataset():
        """Convert raw traces into chat-format dicts for SFTTrainer."""
        dataset = []
        for item in traces:
                menu_text = "\n".join(
                        f"[Chunk {c['idx']}] {c['title']}: {c['gist']}" for c in item["menu"]
                )
                user_content = f"Question: {item['question']}\n\nAvailable chunks:\n{menu_text}"
                assistant_content = format_trace(item)

                dataset.append({"messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content},
                ]})
        return dataset

    chat_data = build_chat_dataset()
    print(f"Built {len(chat_data)} training examples")

    # ================================================================
    # Tokenize
    # ================================================================
    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth.chat_templates import get_chat_template, standardize_sharegpt

    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

    dataset = Dataset.from_list(chat_data)
    dataset = standardize_sharegpt(dataset)

    def formatting_func(examples):
        texts = []
        key = "conversations" if "conversations" in examples else "messages"
        for msgs in examples[key]:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False,
            )
            texts.append(text)
        return {"text": texts}

    dataset = dataset.map(formatting_func, batched=True)
    print(f"Tokenized {len(dataset)} examples")

    # Show a few token lengths
    for i in range(min(3, len(dataset))):
        n_tokens = len(tokenizer.encode(dataset[i]["text"]))
        print(f"  Example {i}: {n_tokens} tokens")

    # ================================================================
    # Train
    # ================================================================
    effective_batch = args.batch_size * args.grad_accum
    total_steps = (len(dataset) * args.epochs) // effective_batch
    print(f"\nTraining config:")
    print(f"  Batch size: {args.batch_size} x {args.grad_accum} = {effective_batch} effective")
    print(f"  Epochs: {args.epochs}")
    print(f"  Estimated total steps: {total_steps}")
    print(f"  Output dir: {args.output_dir}")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_ratio=0.03,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=50,
            save_steps=500,
            save_total_limit=2,
            optim="adamw_8bit",
            seed=args.seed,
            report_to="none",
        ),
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
    )

    print("\nTraining...")
    if args.resume:
        print("Resuming from last checkpoint")
        train_result = trainer.train(resume_from_checkpoint=True)
    else:
        train_result = trainer.train()

    print(f"\nTraining complete")
    print(f"Final loss: {train_result.training_loss:.4f}")
    print(f"Total steps: {train_result.global_step}")

    # ================================================================
    # Save Adapters
    # ================================================================
    print(f"\nSaving adapters to: {args.adapter_dir}")
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)

    total_size = sum(
        os.path.getsize(os.path.join(args.adapter_dir, f))
        for f in os.listdir(args.adapter_dir)
    )
    print(f"Adapter size: {total_size / 1e6:.1f} MB")

    # Push to HuggingFace Hub if requested
    if args.push_to_hub:
        print(f"\nPushing to HuggingFace Hub: {args.push_to_hub}")
        model.push_to_hub(args.push_to_hub, private=True)
        tokenizer.push_to_hub(args.push_to_hub, private=True)
        print("Done!")

    # ================================================================
    # Quick Inference Test
    # ================================================================
    print("INFERENCE TEST")

    del trainer
    torch.cuda.empty_cache()

    FastLanguageModel.for_inference(model)

    test_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            "Question: Who invented the telephone and when was it patented?\n\n"
            "Available chunks:\n"
            "[Chunk 0] Alexander Graham Bell: Bell was a Scottish-born inventor.\n"
            "[Chunk 1] Telephone: The telephone is a device for voice communication.\n"
            "[Chunk 2] Thomas Edison: Edison was an American inventor.\n"
            "[Chunk 3] Radio: Radio is the technology of signaling with electromagnetic waves."
        )},
    ]

    inputs = tokenizer.apply_chat_template(
        test_messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    ).to("cuda")

    attention_mask = torch.ones_like(inputs)
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    ]

    outputs = model.generate(
        input_ids=inputs,
        attention_mask=attention_mask,
        max_new_tokens=256,
        eos_token_id=terminators,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )

    generated = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
    print(generated)
    print("=" * 60)
    print("\nAll done!")


if __name__ == "__main__":
    main()