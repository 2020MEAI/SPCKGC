# Structure-Preference Aware Causal Debiasing for Knowledge Graph Completion

This repository contains the implementation of a novel causal debiasing framework integrating structure-aware representation learning and interaction-aware preference learning to mitigate structural bias in knowledge graph completion.

---

## Environment Setup

This project is implemented in Python 3.9 and tested with PyTorch >=1.1.0 and CUDA 12.1.

Recommended steps to create and activate the environment:

```bash
conda create -n spckgc_env python=3.9
conda activate spckgc_env
pip install -r requirements.txt
 `````

## Datasets

The four public benchmark datasets for link prediction experiments are located in their corresponding subdirectories under ./data/, as listed below.

- **Freebase:** `FB15k-237`
- **Kinship:** `kinship`
- **Nell:** `NELL-995`



## Preprocessing

Before the first run, please execute the following command to prepare necessary files:

```bash
sh prepare.sh
 `````

## Training
Reproduce the results reported in the paper by running the following commands for each dataset:

### FB15k-237

```bash
python3 main.py \
  --data ./data/FB15k-237/ \
  --dataset FB15k-237 \
  --output_folder ./checkpoints/fb/out/ \
  --lr 1e-3 \
  --epochs_gat 3200 \
  --epochs_conv 200 \
  --batch_size_gat 272115 \
  --drop_GAT 0.5 \
  --weight_decay_conv 5e-7 \
  --valid_invalid_ratio_conv 40 \
  --out_channels 50 \
  --drop_conv 0.2 \
 `````
### NELL-995

```bash
python3 main.py \
  --data ./data/NELL-995/ \
  --dataset NELL-995 \
  --output_folder ./checkpoints/nell/out/ \
  --lr 1e-3 \
  --epochs_gat 3000 \
  --epochs_conv 200 \
  --batch_size_gat 149678 \
  --drop_GAT 0.5 \
  --weight_decay_conv 5e-6 \
  --valid_invalid_ratio_conv 40 \
  --out_channels 400 \
  --drop_conv 0.3 \
 `````

### Kinship

```bash
python3 main.py \
  --data ./data/kinship/ \
  --dataset kinship \
  --output_folder ./checkpoints/kinship/out/ \
  --lr 1e-2 \
  --epochs_gat 4000 \
  --epochs_conv 400 \
  --batch_size_gat 8544 \
  --drop_GAT 0.3 \
  --entity_out_dim 300 \
  --weight_decay_conv 1e-5 \
  --valid_invalid_ratio_conv 10 \
  --entity_out_dim [200,200] \
  --out_channels 50 \
  --drop_conv 0.0
 `````

## Evaluation Metrics 
The evaluation metrics include:

* Mean Reciprocal Rank (MRR)

* Hits@1

* Hits@3

* Hits@10

## Results

Experimental results are reported and analyzed in the paper.

