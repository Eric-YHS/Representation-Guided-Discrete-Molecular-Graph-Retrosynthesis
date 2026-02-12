# Representation-Guided Discrete Molecular Graph Retrosynthesis (GRG)

Official implementation of **GRG** (Representation-Guided Discrete Molecular Graph Retrosynthesis).
GRG performs single-step retrosynthesis by modeling reactant graphs conditioned on product graphs, while using **representation guidance** from a pretrained teacher encoder (e.g., **Uni-RXN**).

## Quickstart (USPTO-50k)

```bash
# 1) Create environment
conda create -n grg python=3.9 rdkit=2023.09.5 -c conda-forge -y
conda activate grg
pip install -r requirements.txt

# 2) Download USPTO-50k split CSVs
python scripts/download_uspto50k.py

# 3) Generate Uni-RXN reactant node embeddings (required)
#    - clone Uni-RXN under third_party/Uni-RXN (see third_party/README.md)
#    - download the Uni-RXN pretrained checkpoint
python scripts/unirxn_encode_uspto50k_react_nodes.py \
  --unirxn_dir third_party/Uni-RXN \
  --checkpoint <path/to/unirxn.ckpt> \
  --splits train,val

# 4) Train GRG
python train.py --config configs/grg.yaml --model GRG
```

## Installation

We recommend Python 3.9. GPU is optional but strongly recommended.

```bash
conda create -n grg python=3.9 rdkit=2023.09.5 -c conda-forge -y
conda activate grg
pip install -r requirements.txt
```

## Data (USPTO-50k)

GRG expects the USPTO-50k split CSVs in:

```
data/uspto50k/raw/uspto50k_train.csv
data/uspto50k/raw/uspto50k_val.csv
data/uspto50k/raw/uspto50k_test.csv
```

The dataset is processed automatically on first run and cached under:

```
data/uspto50k/processed_retrobridge_extra_nodes/
```

## Teacher embeddings (Uni-RXN, required)

GRG uses **reactant node embeddings** from a pretrained teacher model for representation guidance / alignment.
The raw files are expected under `embeddings/`:

```
embeddings/rxn_encoded_react_nodes_uspto50k_train.pt
embeddings/rxn_encoded_react_nodes_uspto50k_val.pt
```

During training, GRG will automatically run PCA whitening + L2 normalisation and cache:

```
embeddings/react_nodes_256_train.pt
embeddings/react_nodes_256_val.pt
```

We do not vendor Uni-RXN in this repository. See `third_party/README.md` for setup instructions.

## Training

Recommended config: `configs/grg.yaml` (same hyperparameters as `configs/retrobridge.yaml`, but with a clearer name).

```bash
python train.py --config configs/grg.yaml --model GRG
```

Disable Weights & Biases logging (optional):

```bash
python train.py --config configs/grg.yaml --model GRG --disable_wandb
```

## Sampling

```bash
python sample.py \
  --config configs/grg.yaml \
  --checkpoint <path/to/checkpoint.ckpt> \
  --samples outputs/samples \
  --model GRG \
  --mode test \
  --n_samples 10 \
  --n_steps 500 \
  --sampling_seed 1
```

Samples are saved to:

```
outputs/samples/uspto50k_test/<checkpoint>_T=500_n=10_seed=1.csv
```

## Evaluation (Top-k)

```bash
python evaluate_topk.py outputs/samples/uspto50k_test/<your_samples>.csv --score_column frequency
```

## Optional: round-trip / forward validation (MolecularTransformer)

Some evaluation utilities can optionally use MolecularTransformer.
We do not vendor it; clone it under `third_party/MolecularTransformer/` (see `third_party/README.md`).

```bash
python evaluate_topk_frequency_mt.py outputs/samples/uspto50k_test/<your_samples>.csv \
  --mol_trans_dir third_party/MolecularTransformer
```

## License

CC BY-NC 4.0 (see `LICENSE.txt`).

