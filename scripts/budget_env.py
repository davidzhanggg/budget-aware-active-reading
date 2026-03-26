import json
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple

# -------------------------------------------------------------------
# HOTPOTQA EVALUATION FUNCTIONS
# -------------------------------------------------------------------
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    if not isinstance(s, str):
        s = str(s)
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_f1(a_gold, a_pred):
    """Compute the F1 score between the true answer and predicted answer."""
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    
    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    
    if num_same == 0:
        return 0.0
        
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    
    return f1

# -------------------------------------------------------------------
# ENVIRONMENT CLASSES
# -------------------------------------------------------------------
@dataclass
class EpisodeResult:
    qid: str
    question: str
    correct_answer: str
    predicted_answer: str
    is_correct: bool
    chunks_read: List[int]
    num_chunks_read: int
    total_chunks_available: int
    efficiency: float

class BudgetEnv:
    def __init__(self, oracle_traces_path: str, tokenizer=None, max_chunks_per_episode: int = 10, chunk_cost: float = 0.1, correctness_reward: float = 1.0):
        with open(oracle_traces_path, 'r') as f:
            data = json.load(f)
            self.traces = data.get("traces", data)
        self.tokenizer = tokenizer
        self.chunk_cost = chunk_cost
        self.correctness_reward = correctness_reward
        self.current_trace = None
        self.prompt = ""
        self.chunks_read = []

        # EXACT SYSTEM PROMPT
        self.system_prompt = (
            "You are an Active Reader agent. You are given a question and a menu of "
            "document chunks (title + first sentence). You have a limited token budget.\n\n"
            "Your actions:\n"
            "- READ_<i>: Read the full content of chunk i (costs tokens)\n"
            "- THINK: Reason about what you have read so far\n"
            "- ANSWER: <your answer>: Provide your final answer and stop\n\n"
            "Be efficient: only read chunks that are likely relevant to the question. "
            "Read as few chunks as possible while still answering correctly."
        )

    def reset(self, trace_idx: int) -> str:
        self.current_trace = self.traces[trace_idx]
        self.chunks_read = []

        # EXACT MENU FORMAT
        menu_text = "\n".join(f"[Chunk {c['idx']}] {c['title']}: {c['gist']}" for c in self.current_trace["menu"])

        # EXACT LLAMA-3 TEMPLATE
        self.prompt = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{self.system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            f"Question: {self.current_trace['question']}\n\n"
            f"Available chunks:\n{menu_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        return self.prompt

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        reward = 0.0
        done = False
        info = {}

        if action.startswith("READ_"):
            chunk_id = int(re.search(r'\d+', action).group())
            self.chunks_read.append(chunk_id)
            reward -= self.chunk_cost
            chunk_data = next((c for c in self.current_trace["menu"] if c["idx"] == chunk_id), None)

            if chunk_data:
                self.prompt += f"READ_{chunk_id}\n[Content of Chunk {chunk_id}]: {chunk_data['full_text']}\n"
                info = {'chunk_id': chunk_id, 'chunk_title': chunk_data['title']}
            return self.prompt, reward, done, info

        elif action.startswith("THINK"):
            self.prompt += "THINK\n"
            return self.prompt, 0.0, False, {'thought': True}

        elif action.startswith("ANSWER:"):
            done = True
            predicted_ans = action.replace("ANSWER:", "").strip()
            correct_ans = str(self.current_trace["answer"]).strip()

            # --- NEW: More forgiving logic for long LLM answers ---
            f1_score = compute_f1(correct_ans, predicted_ans)
            clean_pred = normalize_answer(predicted_ans)
            clean_gold = normalize_answer(correct_ans)
            
            # Correct if F1 is good, OR if the clean gold string is inside the clean prediction string
            is_correct = bool((f1_score > 0.4) or (len(clean_gold) > 0 and clean_gold in clean_pred))
            
            reward += self.correctness_reward if is_correct else -self.correctness_reward
            self.prompt += f"ANSWER: {predicted_ans}\n"
            info = {'is_correct': is_correct, 'predicted_answer': predicted_ans, 'f1_score': f1_score}
            return self.prompt, reward, done, info

        # Model gave up or output invalid text
        done = True
        return self.prompt, -self.correctness_reward, done, {'error': 'model_gave_up', 'is_correct': False}

    def get_episode_result(self) -> EpisodeResult:
        pred_ans = "Failed"
        
        # 1. Find ALL instances of 'ANSWER:' in the prompt history
        ans_matches = re.findall(r'ANSWER:\s*(.*)', self.prompt, re.IGNORECASE)
        
        # 2. Grab the LAST one
        if ans_matches: 
            pred_ans = ans_matches[-1].strip()

        correct_ans = str(self.current_trace["answer"]).strip()
        
        # --- NEW: More forgiving logic for final logging ---
        f1_score = compute_f1(correct_ans, pred_ans)
        clean_pred = normalize_answer(pred_ans)
        clean_gold = normalize_answer(correct_ans)
        is_correct = bool((f1_score > 0.4) or (len(clean_gold) > 0 and clean_gold in clean_pred))
        
        total_avail = len(self.current_trace["menu"])

        return EpisodeResult(
            qid=self.current_trace.get("qid", "unknown"),
            question=self.current_trace["question"],
            correct_answer=correct_ans,
            predicted_answer=pred_ans,
            is_correct=is_correct,
            chunks_read=self.chunks_read,
            num_chunks_read=len(self.chunks_read),
            total_chunks_available=total_avail,
            efficiency=1.0 - (len(self.chunks_read) / total_avail) if total_avail > 0 else 0.0
        )