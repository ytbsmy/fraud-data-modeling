# Fraud Data Modeling Pipeline

Train a LightGBM fraud classifier, compare it against a model using basic transaction features, and select alert thresholds on a chronological validation split. Evaluate the final model on a later holdout period or use the saved model to score new transactions.

## Setup

Use Python 3.11 or 3.12. On macOS, LightGBM may require the OpenMP runtime (`brew install libomp`).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Keep the input CSVs in a local `data/` directory or pass their absolute paths. The inputs need `trans_date_trans_time`, `cc_num`, `merchant`, `category`, `gender`, `state`, `amt`, `lat`, `long`, `merch_lat`, `merch_long`, `city_pop`, and `dob`. Evaluation also requires binary `is_fraud` labels. The holdout must start after the training period.

Generate a local HMAC key once, save it securely, and reuse it for scoring with the same model. Never commit the key or transaction data.

```sh
export FRAUD_HASH_KEY="$(openssl rand -hex 32)"
python fraud_workflow.py evaluate --train data/fraudTrain.csv \
  --holdout data/fraudTest.csv --out runs/evaluation
```

The run produces metrics, threshold recommendations, a data quality report, holdout scores, and `model_bundle.pkl` under the output directory. Keep row-level scores private. Load model bundles only from sources you trust, since pickle can execute code.

```sh
python fraud_workflow.py score --bundle runs/evaluation/model_bundle.pkl \
  --history data/fraudTrain.csv --new data/new_transactions.csv \
  --out runs/scored.csv
```

Defaults for the model, validation split, history mode, and fraud costs are in `config.json`. Transactions with identical timestamps can contribute to one another's history according to processing order. If strict point-in-time availability is required, supply reliable transaction ordering before using the model for that purpose.


## Download the dataset

The raw CSVs are hosted in [SquareBracket/fraud_detection on Hugging Face](https://huggingface.co/SquareBracket/fraud_detection/tree/main). If you already have both files, place them in `data/` or pass their paths to the pipeline. Otherwise, run these commands from the project directory:

```sh
mkdir -p data
curl -fL --retry 3 -o data/fraudTrain.csv https://huggingface.co/SquareBracket/fraud_detection/resolve/main/fraudTrain.csv
curl -fL --retry 3 -o data/fraudTest.csv https://huggingface.co/SquareBracket/fraud_detection/resolve/main/fraudTest.csv
```

Git ignores the local `data/` directory.
