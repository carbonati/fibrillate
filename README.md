# FIBRILLATE

This repository includes source code for the paper "Artificial Intelligence-Enabled Pre-Hospital ECG Analysis for Prediction of Impending Ventricular Fibrillation During Acute Myocardial Infarction – The FIBRILLATE Proof-of-Concept Study" by Rodrigue et al. (2026)

![STEMI progressing to ventricular fibrillation](assets/stemi_to_vf_example.png)

## Install

```bash
pip install -e .
```

## Data

Pretraining uses three public ECG databases: MIMIC-IV-ECG (~800k), CODE-15% (~345k), and PTB-XL (~22k)

### Download

```bash
# PTB-XL and CODE-15% (public)
python scripts/download_pretrain_data.py --datasets ptbxl code15 --data-dir data/pretraining

# MIMIC-IV-ECG + MIMIC-iV clinical tables (requires PhysioNet access)
python scripts/download_pretrain_data.py \
  --datasets mimic mimic_clinical mimic_ed \
  --data-dir data/pretraining \
  --physionet-user <user> \
  --physionet-password <password>
```

### Prepare

```bash
python scripts/prepare_pretraining_data.py \
  --working-dir data/pretraining \
  --output-dir data/preprocessed
```

This writes `data/preprocessed/<DATASET>/cohort.csv` and per-study `data.npy` waveforms for each dataset.

## Pretrain

```bash
python scripts/pretrain.py \
  --config configs/pretrain.yaml \
  --cohort_csv data/preprocessed/pretrain_cohort.csv \
  --output_dir checkpoints/pretrain
```

## Fine-tune

```bash
python scripts/train.py \
  --config configs/train.yaml \
  --cohort_csv data/fibrillate_cohort.csv \
  --output_dir checkpoints/train
```

## Evaluate

```bash
python scripts/evaluate.py \
  --model_checkpoint checkpoints/train/fold_0/best_model.pt \
  --cohort_csv data/test_cohort.csv \
  --config configs/train.yaml \
  --output_dir results/
```


## Explainability

![Median beat comparison by infarct location](assets/median_beat_comparision_by_location.png)
