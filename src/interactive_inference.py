import json
from pathlib import Path
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from budget_env import BudgetEnv, EpisodeResult
from typing import List, Dict
from tqdm import tqdm
import re

class ActiveReaderInference:
    def __init__(self, model, tokenizer, env: BudgetEnv, max_new_tokens_per_step: int = 150, temperature: float = 0.3, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.env = env
        self.max_new_tokens = max_new_tokens_per_step
        self.temperature = temperature
        self.device = device
        self.model.eval()
        self.model.to(device)

    def run_episode(self, trace_idx: int, verbose: bool = False) -> EpisodeResult:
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
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # We don't need to strip anything out anymore, we just read the raw text!
        generated_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=False)

        lines = generated_text.split('\n')
        has_thought = False
        
        for line in lines:
            line = line.strip()
            
            # THE SMART REGEX: Grab the answer, but stop at the first '<'
            if "ANSWER:" in line:
                match = re.search(r'ANSWER:\s*([^<]*)', line, re.IGNORECASE)
                if match:
                    ans = match.group(1).strip()
                    return f"ANSWER: {ans}"
            
            if "READ_" in line:
                match = re.search(r'READ_(\d+)', line)
                if match: 
                    return f"READ_{match.group(1)}"
            
            if "THINK" in line:
                has_thought = True
                
        if has_thought:
            return "THINK"

        return "GAVE_UP"

    def evaluate_dataset(self, num_examples: int = 100) -> Dict:
        results = []
        for idx in tqdm(range(num_examples), desc="Evaluating"):
            try: results.append(self.run_episode(idx))
            except Exception as e: continue

        metrics = self._compute_metrics(results)
        return {'results': results, 'metrics': metrics, 'num_evaluated': len(results)}

    def _compute_metrics(self, results: List[EpisodeResult]) -> Dict:
        if not results: return {}
        total = len(results)
        correct = sum(1 for r in results if r.is_correct)
        total_avail = sum(r.total_chunks_available for r in results)
        total_read = sum(r.num_chunks_read for r in results)

        return {
            'accuracy': correct / total,
            'num_correct': correct,
            'num_total': total,
            'avg_chunks_read': total_read / total,
            'avg_chunks_available': total_avail / total,
            'token_savings': 1 - (total_read / total_avail) if total_avail > 0 else 0
        }

def main():
    print("="*80 + "\n ACTIVE READER EVALUATION\n" + "="*80)
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("unsloth/llama-3-8B-bnb-4bit")
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained("unsloth/llama-3-8B-bnb-4bit", quantization_config=BitsAndBytesConfig(load_in_4bit=True), device_map="auto")
    model = PeftModel.from_pretrained(base_model, "s2277161/active-reader-adapters")

    env = BudgetEnv("oracle_traces_dev.json", tokenizer=tokenizer)
    inference = ActiveReaderInference(model=model, tokenizer=tokenizer, env=env)

    eval_results = inference.evaluate_dataset(100)
    metrics = eval_results['metrics']
    results = eval_results['results']

    print("\n" + "="*80 + "\n EVALUATION RESULTS\n" + "="*80)
    print(f"\nACCURACY: {metrics['accuracy']:.2%} ({metrics['num_correct']}/{metrics['num_total']})")
    print(f"EFFICIENCY: {metrics['avg_chunks_read']:.1f} chunks read out of {metrics['avg_chunks_available']:.1f}")
    print(f"TOKEN SAVINGS: {metrics['token_savings']:.2%}\n")

    import json
    
    output = {
        'metrics': metrics,
        'results': [
            {
                'qid': r.qid,
                'question': r.question,
                'predicted': r.predicted_answer,
                'correct_answer': r.correct_answer,
                'is_correct': r.is_correct,
                'chunks_read': r.chunks_read,
                'num_chunks_read': r.num_chunks_read,
                'total_chunks': r.total_chunks_available,
                'efficiency': r.efficiency
            }
            for r in results
        ]
    }

    with open(_REPO_ROOT / "logs" / "evaluation_results_dev.json", 'w') as f:
        json.dump(output, f, indent=2)

    print("Saved all metrics and examples to evaluation_results_final.json")

if __name__ == "__main__":
    main()