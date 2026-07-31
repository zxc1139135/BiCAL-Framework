# BiCAL

This package implements bias-calibrated membership inference with semantic controls, masked-LM neighborhoods, CSW/LD residuals, unlabeled standardization, fusion, and the paper metrics.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[full,test]"
pytest -q
```

The released SRL archive requires an older dependency stack than the target-model runtime. `environment-srl.yml` defines a separate worker environment, and `scripts/srl_worker.py` exposes the paper SRL model through a persistent JSON-lines process. This avoids downgrading the Transformers environment used for the target models.

## Download models and datasets

```bash
PYTHONPATH=src python scripts/fetch_resources.py \
  --manifest configs/resources.yaml --output artifacts --dry-run

PYTHONPATH=src python scripts/fetch_resources.py \
  --manifest configs/resources.yaml --output artifacts \
  --name wikimia_128 --name neighborhood_roberta_large \
  --name allennlp_srl_archive
```

MIMIR and the Llama 3 checkpoints are gated. Accept the provider terms first, then set `HF_TOKEN`:

```bash
export HF_TOKEN=<APPROVED_TOKEN>
PYTHONPATH=src python scripts/fetch_resources.py \
  --manifest configs/resources.yaml --output artifacts \
  --name mimir_wikipedia --name llama3_8b
```

A gated resource without approved access fails with a clear error. It is never replaced with another dataset or model. Successful acquisitions are recorded in `artifacts/resources.lock.json`.

## Export benchmarks

Examples:

```bash
bical prepare \
  --repo-id swj0419/WikiMIA \
  --dataset-name wikimia \
  --split WikiMIA_length128 \
  --output work/wikimia.jsonl

bical prepare \
  --repo-id iamgroot42/mimir \
  --dataset-name mimir-wikipedia \
  --dataset-config 'wikipedia_(en)' \
  --split ngram_7_0.2 \
  --token "$HF_TOKEN" \
  --output work/mimir-wikipedia.jsonl
```

`normalize_benchmark` supports direct `label` fields and paired `member`/`nonmember` fields while preserving the original membership definition.

## Build the replacement vocabulary

The paper uses Wikidata replacements filtered to 500--5,000 occurrences per million tokens. The package separates label acquisition from corpus-frequency measurement so the frequency is computed on the selected experiment corpus.

```bash
bical fetch-wikidata \
  --entity-type LOCATION --limit 5000 \
  --user-agent '<REPRODUCTION_CONTACT_STRING>' \
  --output work/locations.csv

bical attach-frequencies \
  --entities work/locations.csv \
  --corpus work/wikimia.jsonl \
  --output work/vocabulary.csv
```

Temporal replacements are generated locally and then measured on the same experiment corpus:

```bash
bical build-time-labels --start-year 1900 --end-year 2030 --output work/times.csv
```

Merge the raw CSV files before running `attach-frequencies`. `load_vocabulary` reads CSV or JSONL and the control builder applies the paper's frequency, semantic-role, ROUGE-2, and loss-matching filters.

## Run the attack

```bash
conda env create -f environment-srl.yml

bical extract \
  --config configs/paper.yaml \
  --input work/wikimia.jsonl \
  --output outputs/signals.jsonl \
  --model artifacts/models/pythia_6_9b \
  --srl-worker-command "conda run -n bical-srl python -u scripts/srl_worker.py --archive artifacts/files/allennlp_srl_archive/structured-prediction-srl-bert.2020.12.15.tar.gz" \
  --vocabulary work/vocabulary.csv \
  --neighborhood-device 0

bical evaluate \
  --config configs/paper.yaml \
  --input outputs/signals.jsonl \
  --output-dir outputs/evaluation
```

The signal file records accepted controls, abstentions, control attempts, CSW residuals, and LD residuals. Evaluation writes the calibrator, per-record scores, and AUC/low-FPR metrics.
