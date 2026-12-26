# Criminal Charge Prediction

This repository contains the datasets and training code accompanying *Criminal Charge Prediction for Confusable Labels under Imbalanced Samples*. The scripts fine-tune Chinese BERT models to predict a criminal charge from a case description.

## Datasets

Each UTF-8 CSV has two columns, the charge label followed by the case text. The files are distributed without headers. Counts below refer to CSV records.

| Dataset | Train | Validation | Test | Total | Training labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Charge_L | [62,514](Datasets/Charge_L/large_train0.8.csv) | [7,808](Datasets/Charge_L/large_val0.1.csv) | [7,853](Datasets/Charge_L/large_test0.1.csv) | 78,175 | 193 |
| TW-LegalBench (LJP) | [11,463](Datasets/TW-LegalBench%20%28LJP%29/ljp_train.csv) | [1,445](Datasets/TW-LegalBench%20%28LJP%29/ljp_val.csv) | [1,417](Datasets/TW-LegalBench%20%28LJP%29/ljp_test.csv) | 14,325 | 107 |

Use the validation split for checkpoint selection and reserve the test split for a separate evaluation.

## Training scripts

| Script | Purpose |
| --- | --- |
| [code/finetuned-bert.py](code/finetuned-bert.py) | Fine-tunes BERT on Charge_L with projected gradient descent (PGD) adversarial training and a top-two logit adjustment. Supports CPU and selectable CUDA devices via `--gpu_ids`. |
| [TW_Logit/finetuned-bert_LA2.py](TW_Logit/finetuned-bert_LA2.py) | Fine-tunes BERT on TW-LegalBench (LJP) with PGD and training-time logit adjustment based on training-set class frequencies. Uses `cuda:0`. |
| [TW_Logit/finetuned-bert_LA.py](TW_Logit/finetuned-bert_LA.py) | Runs the same TW-LegalBench (LJP) training procedure on `cuda:1`, with separate default output directories. |
| [code/PGD.py](code/PGD.py) | Implements the shared PGD perturbations on model embeddings. |

## Setup

Install the Python dependencies in a virtual environment. The two TW-LegalBench scripts require a CUDA-enabled PyTorch installation and a GPU.

```bash
python -m pip install torch transformers numpy loguru tensorboard
```

Prepare a local pretrained BERT model and its tokenizer. The examples use `./models/chinese-bert-wwm-ext` as the model directory. Run the commands in Bash from the repository root.

Make these adjustments to the chosen script in your local copy before training.

- **All training scripts.** The epoch-end `torch.save` call uses a machine-specific absolute path. Save into `config.checkpoint_dir` instead. Use `torch.save(model, os.path.join(config.checkpoint_dir, f"model{epoch}.pth"))` in the Charge_L script and use `model_to_save` as the first argument in the TW scripts. The `--checkpoint_dir` argument already controls validation checkpoints.
- **Charge_L.** The current CSV reader skips the first row. To use every record in the bundled splits, replace the CSV-loading block in `CustomDataset.__init__` with the block below. The TW readers already accept the bundled headerless CSV files.

```python
with open(data_path, encoding="utf-8-sig", newline="") as f:
    for label, text in csv.reader(f):
        self.text_list.append(text)
        self.label_list.append(label)
```

### Charge_L

```bash
python code/finetuned-bert.py \
  --seed 123 \
  --num_labels 193 \
  --model_path ./models/chinese-bert-wwm-ext \
  --train_data_path Datasets/Charge_L/large_train0.8.csv \
  --eval_data_path Datasets/Charge_L/large_val0.1.csv \
  --checkpoint_dir runs/charge_l/checkpoints \
  --tensorboard_dir runs/charge_l/tensorboard \
  --log_dir runs/charge_l/logs
```

### TW-LegalBench (LJP)

Make the shared `PGD` module importable by adding `code/` to `PYTHONPATH`. Set `--tau 0` to disable the class-prior adjustment.

```bash
export PYTHONPATH="$PWD/code"

python TW_Logit/finetuned-bert_LA2.py \
  --seed 123 \
  --num_labels 107 \
  --tau 0.5 \
  --model_path ./models/chinese-bert-wwm-ext \
  --train_data_path "Datasets/TW-LegalBench (LJP)/ljp_train.csv" \
  --eval_data_path "Datasets/TW-LegalBench (LJP)/ljp_val.csv" \
  --checkpoint_dir runs/tw_ljp/checkpoints \
  --tensorboard_dir runs/tw_ljp/tensorboard \
  --log_dir runs/tw_ljp/logs
```

The scripts log training loss and validation accuracy to TensorBoard and save validation checkpoints under `--checkpoint_dir`.
