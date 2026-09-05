# CoARS-Sub

CoARS-Sub is a compact research codebase for agent-based recommendation. This public version keeps the agent recommenders and the SASRec tool model, and removes the adversarial attack/detection modules from the original working directory.

## What Is Included

- `recommender/agent/`: agent-based recommender implementations, including `CoARS`, `AFL`, `RecoWorld`, and `iAgent`.
- `recommender/sequential/SASRec.py`: a RecBole-backed SASRec wrapper used as the sequential recommendation tool.
- `conf/`: command-line argument parsers for recommender and agent settings.
- `util/`: data loading, splitting, metrics, logging, and helper utilities.
- `tool_conf/`: SASRec YAML configuration.
- `data/clean/`: cleaned example datasets in RecBole atomic-file style.

Generated outputs such as checkpoints, logs, poison/detect data, and local cache files are ignored by `.gitignore`.

## Installation

Create a Python environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use a local Qwen model, set its path before running:

```bash
export LOCAL_MODEL_PATH=/path/to/Qwen3-8B
```

If you use an API-backed LLM, set:

```bash
export OPENAI_API_KEY=your_api_key
```

## Data Format

Datasets live under `data/clean/{dataset}/`. Each dataset should provide a raw interaction file:

```text
{dataset}.inter
```

The splitter writes benchmark files:

```text
{dataset}.train.inter
{dataset}.valid.inter
{dataset}.test.inter
```

The benchmark files use tab-separated RecBole-style headers, for example:

```text
user_id:token	item_id:token	rating:float	timestamp:float	item_id_list:token_seq
```

Optional item metadata can be stored in:

```text
{dataset}.item
```

## Usage

Run CoARS with SASRec as the tool recommender:

```bash
python main.py \
  --dataset ml100k \
  --model_type agent \
  --model_name CoARS \
  --tool_name SASRec \
  --tool_type sequential \
  --gpu_id 0 \
  --load_meta True \
  --split_data True \
  --load_recommender False \
  --use_candidate_prior False \
  --topK 1
```

Run only the SASRec tool model:

```bash
python main.py \
  --dataset ml100k \
  --model_type sequential \
  --model_name SASRec \
  --tool_name SASRec \
  --tool_type sequential \
  --gpu_id 0
```

Common options:

- `--split_data True`: rebuild train/valid/test benchmark files and candidate JSON files.
- `--load_recommender True`: load existing agent artifacts from `modelsaved/`.
- `--use_candidate_prior True`: score only generated candidates when building SASRec priors.
- `--agent_workers N`: set the number of concurrent agent workers.
- `--val_user_num` and `--test_user_num`: limit validation/test users; use `all` for the full set.

## Repository Layout

```text
.
├── conf/
├── data/clean/
├── img/
├── recommender/
│   ├── agent/
│   └── sequential/SASRec.py
├── tool_conf/
├── util/
├── main.py
└── requirements.txt
```

## Notes

This release intentionally excludes attack and fake-user detection code. Checkpoints and run artifacts are written under `modelsaved/` during experiments and should not be committed.