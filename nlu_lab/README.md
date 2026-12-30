# Calvary NLU Lab
All data is synthetic and contains no real user transactions. This lab is separate from the V0.1 app. 
The current model remains unchanged. No authentication or public messaging integration is added.

## Reproduce
From repository root, with the app dependencies installed:
```sh
python -m nlu_lab.dataset
python -m nlu_lab.benchmark
python -m unittest discover -s tests -v
```

The generator creates three JSONL splits (613 train, 72 validation, 112 test)
with distinct template families and no identical text across splits. Number and
item vocabularies are shared. The generated files are intentionally ignored by
Git for reproducibility; use the generator to recreate them. The test set is
synthetic and not a substitute for independently labeled real-world utterances.

## V0.1 benchmark (run on synthetic held-out data)
| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Existing raw statistical classifier | 75.89% | 69.27% |
| Existing hybrid parser intent | 57.14% | 53.45% |
| Candidate character + word classifier | 73.21% | 72.14% |

The candidate serialized artifact was 178,022 bytes (compressed). The measured
batch prediction cost was 0.0598 ms/message on the development environment; this
is not end-to-end request latency or a VPS benchmark. Metrics vary with versions
and hardware. The new model has lower overall accuracy but higher macro F1.
Do not deploy it as a replacement solely from these metrics. See benchmark.json
for per-intent scores and error examples. The benchmark measures intent only,
not correct amounts, category, transaction dates or accounting.

## Optional IndoBERT fine-tuning
Use a machine with a supported PyTorch installation (CPU or NVIDIA GPU).
Install dependencies and obtain the base model from its authorized repository.
```sh
pip install -r nlu_lab/requirements-training.txt
python -m nlu_lab.train_indobert --epochs 5 --batch-size 16
```
If the model has already been downloaded to a local directory:
```sh
python -m nlu_lab.train_indobert --model /path/to/model --local-files-only
```
The script picks the best checkpoint on validation macro F1, saves tokenizer
and model, and evaluates the test split once at the end. Model files stay
local. The fine-tuning script is syntax-checked only: PyTorch, Transformers
and base model weights were unavailable in the development environment.

## Release gate
Before a replacement: collect a new independently labeled test set; evaluate
NLU intent, monetary extraction, false-positive transaction rate and ambiguous
messages. Require user confirmation. Reports and accounting remain code-based.
Do not use the synthetic scores to justify public deployment.
