# Budget-Aware Active Reading

Budget-Aware Active Reading is a research project on multi-hop question answering. It tests whether a Llama 3 8B model can answer a question accurately while reading only a few of the available passages. The main benchmark is the HotpotQA distractor development set. The repository also includes small out-of-domain evaluations on MuSiQue and 2WikiMultiHopQA.

## How it works

For each question, the model sees a menu of passage titles and first sentences. It can request the full text of passage `i` with `READ_<i>`, take a `THINK` step, or finish with `ANSWER: <answer>`. Each requested passage is added to the prompt before the next decision. The interactive HotpotQA evaluator allows up to 15 action steps per question. [Reading loop](scripts/evaluate_ablation.py) · [Environment](scripts/budget_env.py)

Supervised fine-tuning (SFT) teaches the action format using oracle traces built from annotated supporting passages. Group Relative Policy Optimization (GRPO) starts from an SFT adapter and scores generated completions using answer F1, a penalty for more than three `READ` actions, and a penalty for long answers. The efficiency weight controls the size of the reading penalty. [Reward function](src/compute_reward.py) · [GRPO training](scripts/grpo_training.py)

## Quick start

Run the commands from the repository root unless a command changes directories. Python 3.11 works for the saved SFT report below. It runs on CPU with the standard library and uses predictions already in `logs/`.

```sh
python -X utf8 scripts/compute_sft_metrics.py
```

This reports exact match, token F1, and supporting-passage precision and recall for the saved 250-question SFT run.

For chunk preprocessing, the evaluation framework, and new experiments, create a virtual environment and install the core dependencies. After `python -m venv .venv`, activate it with `source .venv/bin/activate` on Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -r requirements.txt
```

## Run the active reader

New active-reader runs use a CUDA-capable NVIDIA GPU, CUDA-enabled PyTorch, and 4-bit model loading. With CUDA-enabled PyTorch available in the environment, install the additional inference dependencies.

```sh
python -m pip install accelerate bitsandbytes peft tqdm
```

For restricted model or adapter repositories, request access on Hugging Face and authenticate with `hf auth login`. You can also pass a compatible local adapter directory in place of the adapter ID. [Hugging Face model access](https://huggingface.co/docs/hub/models-gated)

### HotpotQA

The evaluator resolves `oracle_traces_dev_0803.json` from its working directory. This example starts from the repository root and saves ten predictions to a new file.

```sh
pushd data
python -X utf8 ../scripts/evaluate_ablation.py --peft_model s2277161/active-reader-grpo-v1-5k --output_file ../results/grpo_smoke.json --max_samples 10
popd
```

The result JSON records each question, predicted and reference answers, selected chunk indices, and chunk counts. The evaluator resumes when the output file already exists. Use a fresh filename when changing adapters or starting a new run.

### Out-of-domain datasets

```sh
python -X utf8 scripts/run_ood_inference.py --data data/musique_ood_test.json --output results/musique_smoke.json --limit 10
python -X utf8 scripts/run_ood_inference.py --data data/2wiki_ood_test.json --output results/2wiki_smoke.json --limit 10
```

Both bundled datasets contain 200 questions. Use `--adapter` to select a checkpoint. The default is `s2277161/active-reader-grpo-ew0.05`.

## Run the baselines

| Baseline | Context selection |
| --- | --- |
| Full context | Pass all available passages to the model. |
| Standard RAG | Retrieve the top `K` passages with BM25 before answering. The default is `K=2`, with TF-IDF available via `--use_tfidf`. |
| Random | Sample `K` passages with a fixed seed before answering. The defaults are `K=2` and seed `42`. |

The standalone baseline scripts use the raw HotpotQA development JSON and a paragraph chunk map, both included under `data/`. Use `data/hotpot_dev_distractor_v1.json` directly. `data/hotpotqa_dev_distractor.json` is a Git symlink that can appear as a text file on Windows. The default Meta Llama 3 8B Instruct model requires Hugging Face access. Use `--model_name` to supply a compatible model ID or local path. [Baseline options and output format](baselines/README.md)

```sh
python -m pip install -r baselines/requirements.txt
python -X utf8 baselines/run_standard_rag.py --gold_file data/hotpot_dev_distractor_v1.json --chunk_file data/chunks_paragraph.json --output results/baseline_rag_top2.json --k 2 --max_questions 10
```

Remove `--max_questions` to run on the full development set. The validator expects complete coverage, so use it after a full run.

```sh
python -X utf8 scripts/validate_predictions.py results/baseline_rag_top2.json data/hotpot_dev_distractor_v1.json
```

The evaluator and plotting script take a JSON object keyed directly by chunk ID. Extract the inner `chunk_mapping` from the bundled paragraph chunk file before scoring or plotting. On a limited run, the evaluator reports missing predictions and computes scores over the questions it evaluates.

```sh
python -X utf8 -c "import json; from pathlib import Path; data = json.loads(Path('data/chunks_paragraph.json').read_bytes()); Path('results/chunk_to_sentences.json').write_text(json.dumps(data['chunk_mapping']), encoding='utf-8')"
python -X utf8 src/evaluate_results.py results/baseline_rag_top2.json data/hotpot_dev_distractor_v1.json --chunk_map results/chunk_to_sentences.json --output results/rag_top2_metrics.json
python -X utf8 baselines/plot_baselines.py --gold_file data/hotpot_dev_distractor_v1.json --chunk_map results/chunk_to_sentences.json --results_dir results --output_dir plots
```

The plotting script discovers `baseline_*.json` prediction files in the results directory. To rebuild the input chunk file, run `python -X utf8 scripts/preprocess_chunk_mapping.py data/hotpot_dev_distractor_v1.json data/chunks_paragraph.json --strategy paragraph`.

To run BM25 and full-context baselines on the same oracle menus as the active reader, use the empirical runner. Its per-question records use the same format as the active-reader logs, and it writes to `scripts/results/`.

```sh
python -X utf8 scripts/run_empirical_baselines.py --oracle data/oracle_traces_dev_0803.json --baseline both --limit 10
```

## Train adapters

Training uses CUDA-enabled PyTorch, Unsloth, `datasets`, and TRL in addition to the model dependencies. The trainer APIs are version-sensitive, and the repository has no pinned training environment. The SFT notebook demonstrates training on ten dummy traces. [SFT notebook](notebooks/sft_training.ipynb)

1. **SFT.** Supply a JSON array or a `{"traces": [...]}` object with training examples containing `question`, `answer`, `gold_chunks`, and `menu`. Each menu item has `idx`, `title`, `gist`, and `full_text`. The bundled `data/oracle_traces_sft.json` uses a separate conversation format and needs conversion before use with this CLI. Use training-split traces to keep the development set held out.

   ```sh
   python -X utf8 scripts/sft_training.py --data_path data/oracle_traces_train.json --adapter_dir active-reader-adapters
   ```

2. **GRPO.** Download `hotpot_train_v1.1.json` to `data/` and start from the SFT adapter. Use `--efficiency_weight` to run the reading-penalty ablation. [HotpotQA downloads](https://hotpotqa.github.io/)

   ```sh
   python -X utf8 scripts/grpo_training.py --sft_model_path active-reader-adapters --data_path data/hotpot_train_v1.1.json --adapter_dir grpo-adapters --max_samples 5000 --efficiency_weight 0.3
   ```

## Recorded results

The checked-in paper table reports the following HotpotQA development results. The BM25, full-context, and GRPO results use 1,000 aligned questions. SFT uses a 250-question subset. [Paper tables](results/paper_tables.tex)

| Model | Answer token F1 | Mean chunks read | Questions |
| --- | ---: | ---: | ---: |
| BM25 RAG (`K=2`) | 48.79% | 2.0 | 1,000 |
| Full context | 63.83% | 10.0 | 1,000 |
| SFT active reader | 65.04% | 2.0 | 250 |
| GRPO (efficiency weight `0.3`) | 65.51% | 2.0 | 1,000 |
| GRPO (efficiency weight `0.1`) | 64.64% | 2.0 | 1,000 |

Both recorded GRPO variants read exactly two chunks per question. The paper's 80% savings figure is based on passage counts (`1 - mean chunks read / 10`). It measures the share of passages skipped, while the standalone baselines also record tokenizer counts for selected passage text.

Regenerate the paper tables and PDF figures from the checked-in logs with the following commands. The script writes into `results/` and `figures/`.

```sh
python -m pip install matplotlib pandas seaborn
python -X utf8 evaluation/generate_paper_artifacts.py
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Active-reading environment, reward function, tokenization, and evaluation utilities |
| `scripts/` | Data preparation, training, inference, validation, and analysis entry points |
| `baselines/` | Full-context, BM25/TF-IDF, and random baseline runners and comparison plots |
| `evaluation/` | Paper artifact generation, ablation plots, and statistical tests |
| `data/` | HotpotQA development data, chunk maps, oracle traces, and prepared out-of-domain datasets |
| `logs/` | Saved predictions and error-analysis outputs |
| `results/` and `figures/` | Paper tables and figures |
| `notebooks/` | SFT training walkthrough |

## License

Original project code owned by `davidzhanggg` is available under the MIT License. Separately owned contributions and third-party materials follow their respective terms. [LICENSE](LICENSE)

- The HotpotQA data and derived benchmark files follow CC BY-SA 4.0. The repository includes the original development set and reformats its passages into chunk maps and oracle traces. [HotpotQA dataset terms](https://github.com/hotpotqa/hotpot#license)
- The MuSiQue and 2WikiMultiHopQA files contain sampled examples reformatted for active-reader evaluation. MuSiQue is distributed under CC BY 4.0. The upstream 2WikiMultiHopQA project publishes an Apache 2.0 license. [MuSiQue dataset terms](https://github.com/StonyBrookNLP/musique#data) · [2WikiMultiHopQA license](https://github.com/Alab-NII/2wikimultihop/blob/main/LICENSE)
- `src/hotpot_evaluate_v1.py` comes from the HotpotQA project. [Upstream evaluation script](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)
- Llama 3 model materials follow Meta's Llama 3 Community License. [Llama 3 terms](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/blob/main/LICENSE)
