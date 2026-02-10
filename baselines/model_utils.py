#!/usr/bin/env python3
"""
Model Loading and Inference Utilities

Provides shared functionality for loading Llama-3-8B with 4-bit quantization
and generating answers with proper prompt formatting.
"""

import torch
from typing import Optional, List
import sys


class LlamaInferenceEngine:
    """
    Wrapper for Llama-3-8B inference with proper prompt formatting.

    Supports both unsloth and standard transformers with 4-bit quantization.
    """

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        use_unsloth: bool = False,
        max_seq_length: int = 4096,
        load_in_4bit: bool = True
    ):
        """
        Initialize the Llama-3 model.

        Args:
            model_name: HuggingFace model identifier
            use_unsloth: Whether to use unsloth for optimization
            max_seq_length: Maximum sequence length
            load_in_4bit: Whether to use 4-bit quantization
        """
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading model: {model_name}")
        print(f"Device: {self.device}")
        print(f"4-bit quantization: {load_in_4bit}")

        if use_unsloth:
            self._load_with_unsloth(max_seq_length)
        else:
            self._load_with_transformers(load_in_4bit)

        print("✓ Model loaded successfully")

    def _load_with_unsloth(self, max_seq_length: int):
        """Load model using unsloth for optimized inference."""
        try:
            from unsloth import FastLanguageModel

            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_name,
                max_seq_length=max_seq_length,
                dtype=None,  # Auto-detect
                load_in_4bit=True,
            )

            # Enable native 2x faster inference
            FastLanguageModel.for_inference(self.model)

            self.using_unsloth = True

        except ImportError:
            print("Warning: unsloth not available, falling back to transformers")
            self._load_with_transformers(load_in_4bit=True)

    def _load_with_transformers(self, load_in_4bit: bool):
        """Load model using standard transformers library."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=False
        )

        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if load_in_4bit and self.device == "cuda":
            # 4-bit quantization config
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=False,
                torch_dtype=torch.float16,
            )
        else:
            # CPU or no quantization
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=False,
            )

            if self.device == "cpu":
                self.model = self.model.to(self.device)

        self.model.eval()
        self.using_unsloth = False

    def format_prompt(
        self,
        question: str,
        context_chunks: List[str],
        system_message: Optional[str] = None
    ) -> str:
        """
        Format prompt for Llama-3-Instruct.

        Uses the official Llama-3 chat template format:
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        ...
        <|start_header_id|>user<|end_header_id|>
        ...
        <|start_header_id|>assistant<|end_header_id|>

        Args:
            question: The question to answer
            context_chunks: List of context chunks
            system_message: Optional system message

        Returns:
            Formatted prompt string
        """
        if system_message is None:
            system_message = (
                "You are a helpful AI assistant that answers questions based on the provided context. "
                "Answer concisely and accurately. If the answer cannot be determined from the context, "
                "say 'Cannot determine from context'."
            )

        # Combine context chunks
        context_text = "\n\n".join(
            f"[Context {i+1}]:\n{chunk}"
            for i, chunk in enumerate(context_chunks)
        )

        # Use chat template if available
        if hasattr(self.tokenizer, 'apply_chat_template'):
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}\n\nAnswer:"}
            ]

            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            # Manual formatting for Llama-3
            prompt = (
                "<|begin_of_text|>"
                "<|start_header_id|>system<|end_header_id|>\n\n"
                f"{system_message}"
                "<|eot_id|>"
                "<|start_header_id|>user<|end_header_id|>\n\n"
                f"Context:\n{context_text}\n\n"
                f"Question: {question}\n\n"
                "Answer:"
                "<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )

        return prompt

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        Generate answer from prompt.

        Args:
            prompt: Formatted prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Whether to use sampling

        Returns:
            Generated answer text
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length - max_new_tokens
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        # Extract only the answer (remove prompt)
        prompt_text = self.tokenizer.decode(
            inputs['input_ids'][0],
            skip_special_tokens=True
        )

        answer = generated_text[len(prompt_text):].strip()

        # Clean up answer
        answer = self._clean_answer(answer)

        return answer

    def _clean_answer(self, answer: str) -> str:
        """Clean up generated answer."""
        # Remove common artifacts
        answer = answer.strip()

        # Remove "Answer:" prefix if present
        if answer.lower().startswith("answer:"):
            answer = answer[7:].strip()

        # Take only the first sentence/paragraph for conciseness
        # (HotpotQA answers are typically short)
        lines = answer.split('\n')
        if lines:
            answer = lines[0].strip()

        # Limit length (HotpotQA answers are usually short)
        if len(answer) > 500:
            sentences = answer.split('.')
            answer = sentences[0] + '.' if sentences else answer[:500]

        return answer

    def generate_answer(
        self,
        question: str,
        context_chunks: List[str],
        **generate_kwargs
    ) -> str:
        """
        High-level interface: format prompt and generate answer.

        Args:
            question: Question to answer
            context_chunks: List of context chunks
            **generate_kwargs: Additional generation parameters

        Returns:
            Generated answer
        """
        prompt = self.format_prompt(question, context_chunks)
        answer = self.generate(prompt, **generate_kwargs)
        return answer


def count_tokens_in_chunks(chunks: List[str], tokenizer) -> int:
    """
    Count total tokens in a list of chunks using the model's tokenizer.

    Args:
        chunks: List of text chunks
        tokenizer: Tokenizer instance

    Returns:
        Total token count
    """
    total = 0
    for chunk in chunks:
        tokens = tokenizer.encode(chunk, add_special_tokens=False)
        total += len(tokens)
    return total


def load_model_with_fallback(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    prefer_unsloth: bool = True
) -> LlamaInferenceEngine:
    """
    Load model with automatic fallback to CPU if GPU unavailable.

    Args:
        model_name: Model identifier
        prefer_unsloth: Try unsloth first

    Returns:
        LlamaInferenceEngine instance
    """
    try:
        return LlamaInferenceEngine(
            model_name=model_name,
            use_unsloth=prefer_unsloth,
            load_in_4bit=torch.cuda.is_available()
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying with transformers without quantization...")

        return LlamaInferenceEngine(
            model_name=model_name,
            use_unsloth=False,
            load_in_4bit=False
        )
