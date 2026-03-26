import json
import torch
import os
import re
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm


from budget_env import BudgetEnv, EpisodeResult
from typing import List, Dict

class ActiveReaderInference:
    def __init__(self, model, tokenizer, env: BudgetEnv, max_new_tokens_per_step: int = 50, temperature: float = 0.0, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.env = env
        self.max_new_tokens = max_new_tokens_per_step
        self.temperature = temperature
        self.device = device
        self.model.eval()
        self.model.to(device)

    def run_episode(self, trace_idx: int) -> EpisodeResult:
        prompt = self.env.reset(trace_idx)
        done = False
        step = 0

        while not done and step < 15:
            step += 1
            model_output = self._generate_action(prompt)
            prompt, reward, done, info = self.env.step(model_output)
            if "model_gave_up" in info.get("error", ""): done = True

        return self.env.get_episode_result()

    def _generate_action(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(self.device)
        
        eot_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        stop_tokens = [self.tokenizer.eos_token_id]
        if eot_token_id is not None:
            stop_tokens.append(eot_token_id)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=stop_tokens
            )
        
        generated_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=False)
        lines = generated_text.split('\n')
        has_thought = False
        
        for line in lines:
            line = line.strip()
            if "ANSWER:" in line:
                match = re.search(r'ANSWER:\s*([^<\ufffd]*)', line, re.IGNORECASE)
                if match: return f"ANSWER: {match.group(1).strip()}"
            if "READ_" in line:
                match = re.search(r'READ_(\d+)', line)
                if match: return f"READ_{match.group(1)}"
            if "THINK" in line:
                has_thought = True
                
        if has_thought: return "THINK"
        return "GAVE_UP"

    def evaluate_dataset(self, output_file: str, num_examples: int) -> Dict:
        results_dicts = []
        
        if os.path.exists(output_file):
            try:
                with open(output_file, 'r') as f:
                    data = json.load(f)
                    results_dicts = data.get('results', [])
                    print(f"\n--- Found existing save file! Resuming from row {len(results_dicts)} ---")
            except Exception as e:
                print(f"Could not load existing file: {e}. Starting from 0.")

        start_idx = len(results_dicts)
        
        for idx in tqdm(range(start_idx, num_examples), desc=f"Evaluating to {output_file}"):
            try: 
                res = self.run_episode(idx)
                res_dict = {
                    'qid': res.qid,
                    'question': res.question,
                    'predicted': res.predicted_answer,
                    'correct_answer': res.correct_answer,
                    'is_correct': res.is_correct,
                    'chunks_read': res.chunks_read,
                    'num_chunks_read': res.num_chunks_read,
                    'total_chunks': res.total_chunks_available,
                    'efficiency': res.efficiency
                }
                results_dicts.append(res_dict)
                
                # Save every 50 rows just in case the Slurm node crashes
                if (idx + 1) % 50 == 0 or idx == num_examples - 1:
                    with open(output_file, 'w') as f:
                        json.dump({'results': results_dicts}, f, indent=2)
                    torch.cuda.empty_cache() 
                    
            except Exception as e: 
                print(f"Error at index {idx}: {e}")
                continue

        return {'results': results_dicts}


def main():
    parser = argparse.ArgumentParser(description="Run Active Reader Inference")
    parser.add_argument("--peft_model", type=str, required=True, help="Path to the trained weights")
    parser.add_argument("--output_file", type=str, required=True, help="Filename to save the JSON results")
    parser.add_argument("--max_samples", type=int, default=1000, help="Cap the rows to save time")
    args = parser.parse_args()

    print("="*80 + f"\nEVALUATING MODEL: {args.peft_model}\n" + "="*80)
    
    tokenizer = AutoTokenizer.from_pretrained("unsloth/llama-3-8B-bnb-4bit")
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model in 4-bit...")
    base_model = AutoModelForCausalLM.from_pretrained(
        "unsloth/llama-3-8B-bnb-4bit", 
        quantization_config=BitsAndBytesConfig(load_in_4bit=True), 
        device_map="auto"
    )
    
    print(f"Applying PEFT adapter from {args.peft_model}...")
    model = PeftModel.from_pretrained(base_model, args.peft_model)

    env = BudgetEnv("oracle_traces_dev_0803.json", tokenizer=tokenizer)
    inference = ActiveReaderInference(model=model, tokenizer=tokenizer, env=env)

    inference.evaluate_dataset(output_file=args.output_file, num_examples=args.max_samples)

    print("\nEVALUATION COMPLETED: Check your folder for the JSON.")

if __name__ == "__main__":
    main()