# CoARS: Self-Distilled Reinforcement Learning for Co-Evolving Agentic Recommender Systems

Official implementation of **Self-Distilled Reinforcement Learning for Co-Evolving Agentic Recommender Systems**, accepted by *IEEE Transactions on Knowledge and Data Engineering (TKDE)*.

**Zongwei Wang**, Min Gao, Hongzhi Yin, Junliang Yu, Tong Chen, Quoc Viet Hung Nguyen, Shazia Sadiq, and Tianrui Li

## Overview

CoARS is a self-distilled reinforcement learning framework for **co-evolving agentic recommender systems (ARS)**. Unlike memory-based approaches that reuse interaction experience primarily as textual context, CoARS enables both the recommender agent (RecAgent) and the user agent (UserAgent) to internalize experience through parameter updates.

CoARS introduces two complementary learning schemes:

- **Interaction Reward (IR):** derives coupled, role-specific supervision from recommendation correctness and UserAgent feedback, allowing both agents to improve through their shared interaction trajectories.
- **Self-Distilled Credit Assignment (SD):** constructs diagnosed references from historical interactions and uses a frozen teacher conditioned on these references to derive token-level credit signals for the student policies. The original rollout is preserved, and the teacher-side reference is used only during learning.

The framework optimizes a RecAgent policy and a shared UserAgent policy via separate LoRA adapters. At inference time, the agents perform multi-turn candidate reranking without teacher-side corrections.

```mermaid
flowchart LR
    H[User history] --> S[SASRec candidate set]
    S --> R[RecAgent]
    R -->|Recommendation and rationale| U[UserAgent]
    U -->|Feedback and rationale| R
    R --> T[Interaction trajectory]
    U --> T
    T --> IR[Interaction reward]
    T --> SD[Self-distilled credit assignment]
    IR --> L[LoRA policy updates]
    SD --> L
    L --> R
    L --> U
```

## Experimental Results

The paper evaluates CoARS on LastFM, MovieLens (100K), and Amazon Musical Instruments, with Qwen3-4B and Qwen3-8B as trainable LLM backbones. GPT-5.4-mini is used only for baselines that do not require parameter updates.

Selected results from Tables III and IV (averaged across five runs):

| Backbone | Metric | LastFM | MovieLens | Instruments |
| :--- | :--- | ---: | ---: | ---: |
| Qwen3-4B | Hit@1 | 0.1838 | 0.1505 | 0.2712 |
| Qwen3-4B | UserAgent F1 | 0.2164 | 0.1954 | 0.2854 |
| Qwen3-8B | Hit@1 | 0.2212 | 0.2631 | 0.3470 |
| Qwen3-8B | UserAgent F1 | 0.3145 | 0.2974 | 0.3812 |

Top-5 results for CoARS with Qwen3-8B (Table VIII):

| Metric | LastFM | MovieLens | Instruments |
| :--- | ---: | ---: | ---: |
| Hit@5 | 0.3384 | 0.4272 | 0.4638 |
| NDCG@5 | 0.2679 | 0.2415 | 0.2457 |

**Evaluation protocol.** These agentic results concern controlled reranking of 20 candidates (the observed next item and 19 SASRec-ranked items), not end-to-end full-catalog retrieval. Hit@1 measures whether the final selected item matches the observed next item. UserAgent F1 measures agreement with target-induced accept/reject labels, not the overall realism of an individual user. Top-5 results in the paper come from separate inference runs that continue past click responses and rank items by acceptance strength.

## Installation

```bash
git clone https://github.com/CoderWZW/CoARS.git
cd CoARS
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For local LLM inference and LoRA training, use a CUDA-capable GPU and a local checkpoint of [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B):

```bash
export LOCAL_MODEL_PATH=/path/to/Qwen3-8B
```

For API-backed agent implementations that support it, set the API key instead:

```bash
export OPENAI_API_KEY=your_api_key
```

A fixed API model is not a substitute for a trainable local backbone in CoARS policy learning.

## Data Preparation

The repository includes MovieLens 100K (`ml100k`) as an example. For other benchmarks, prepare the corresponding datasets under `data/clean/{dataset}/` in RecBole atomic-file format.

| Dataset | Users | Items | Interactions |
| :--- | ---: | ---: | ---: |
| LastFM | 2,100 | 18,745 | 92,834 |
| MovieLens | 943 | 1,682 | 100,000 |
| Instruments | 903,330 | 112,136 | 1,512,530 |

Dataset statistics are from Table II of the paper. The paper uses chronological interactions and a minimum history of five items; 1,000 test instances are sampled for Instruments.

```text
data/clean/{dataset}/
├── {dataset}.inter
├── {dataset}.item
├── {dataset}.train.inter
├── {dataset}.valid.inter
└── {dataset}.test.inter
```

The raw interaction file and item metadata are required when using item names and metadata in agent prompts. The train, validation, and test files can be created by the benchmark splitter. Benchmark interaction files use tab-separated typed fields, for example:

```text
user_id:token    item_id:token    rating:float    timestamp:float    item_id_list:token_seq
```

## Usage

### Run CoARS with SASRec

The following example runs the available local implementation with tool-based candidate generation, per-user reinforcement learning updates, and additive self-distilled credit assignment (`scheme2`):

```bash
python main.py \
  --dataset ml100k \
  --model_type agent \
  --model_name CoARS \
  --model Qwen3-8B \
  --tool_name SASRec \
  --tool_type sequential \
  --gpu_id 0 \
  --load_meta True \
  --split_data True \
  --load_recommender False \
  --candidate_generate_mode tool \
  --use_candidate_prior True \
  --maxEpoch 4 \
  --enable_rl_lora True \
  --rl_update_mode onpolicy \
  --rl_onpolicy_update_interval 1 \
  --rl_onpolicy_in_test False \
  --rl_rec_epochs 3 \
  --rl_user_epochs 3 \
  --rl_lora_r 16 \
  --rl_lora_dropout 0.05 \
  --rl_lr 1e-5 \
  --rl_self_distill_mode scheme2 \
  --rl_sd_teacher_update_mode frozen \
  --rl_sd_dynamic_scale 0.1 \
  --use_rl_lora_in_test True \
  --topK 1
```

The entry point prepares the benchmark files and SASRec tool, collects interaction trajectories during validation warmup, updates the agent adapters, and evaluates on the test split.

**Paper configuration and release defaults.** Section IV of the paper specifies rank 16, learning rate 1e-5, LoRA dropout 0.05, three optimization epochs per agent per user rollout, a frozen teacher, a four-turn top-1 interaction limit, and deterministic decoding with up to 2048 new tokens. The paper sets both self-distillation coefficients and the peer-similarity coefficient to 0.1. The example above explicitly selects the available corresponding CLI options, but the current code has different internal defaults (including a 512-token local generation limit). It is a configuration example, not a claim of exact reproduction of every reported result. In particular, changing `--topK` alone does not implement the paper's independent top-5 inference protocol.

Useful options:

| Option | Description |
| :--- | :--- |
| `--split_data True` | Regenerate the benchmark files and candidate JSON files. |
| `--candidate_generate_mode tool` | Generate candidates using the recommender tool rather than random sampling. |
| `--config_file_path` | Specify a dataset-specific SASRec YAML configuration. |
| `--load_recommender True` | Load existing artifacts for test inference. |
| `--rl_self_distill_mode none` | Disable self-distillation for an interaction-reward-only run. |
| `--agent_workers N` | Set the number of concurrent agent workers. |
| `--val_user_num`, `--test_user_num` | Limit validation/test users; use `all` for the full eligible set. |
| `--save_dir` | Select an output directory; use separate directories for independent experiment runs. |

### Run SASRec Only

```bash
python main.py \
  --dataset ml100k \
  --model_type sequential \
  --model_name SASRec \
  --tool_name SASRec \
  --tool_type sequential \
  --gpu_id 0
```

### Evaluate Saved Interactions

```bash
python recommender/agent/CoARS/CoARS_eval.py \
  --root modelsaved/CoARS/ml100k/clean/agent_memory/shared
```

This utility reports per-turn UserAgent precision, recall and F1, along with an any-turn RecAgent hit diagnostic and final-turn joint correctness. The any-turn hit diagnostic is distinct from the final-item Hit@1 reported in the paper.

## Repository Structure

```text
.
├── conf/                         # Command-line configuration
├── data/clean/ml100k/            # Example MovieLens 100K data
├── recommender/
│   ├── agent/
│   │   ├── CoARS/
│   │   │   ├── model.py          # Interaction, rewards, and agent training
│   │   │   ├── constant/         # Dataset-specific prompt templates
│   │   │   ├── dataset/          # Agent data handling
│   │   │   ├── utils/
│   │   │   │   └── reinforce_pp_lora.py  # RL and self-distillation
│   │   │   └── CoARS_eval.py     # Interaction evaluation
│   │   ├── AFL.py
│   │   └── iAgent.py
│   └── sequential/SASRec.py      # Sequential recommendation tool
├── tool_conf/                    # SASRec YAML configuration
├── util/                         # Data splitting, metrics, and utilities
├── main.py                       # Main entry point
└── requirements.txt
```

The repository provides CoARS and selected agent baselines (AFL and iAgent). Other baselines in the paper are not included in this release.

Generated checkpoints, interaction records, and adapters are written under the configured output directory (`modelsaved/` by default).

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{wang2026coars,
  title   = {Self-Distilled Reinforcement Learning for Co-Evolving Agentic Recommender Systems},
  author  = {Wang, Zongwei and Gao, Min and Yin, Hongzhi and Yu, Junliang and
             Chen, Tong and Nguyen, Quoc Viet Hung and Sadiq, Shazia and Li, Tianrui},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2026},
  note    = {Accepted for publication}
}
```

The citation will be updated with the DOI and bibliographic details once available.
