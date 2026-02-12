# Third-party dependencies (not vendored)

This repository does **not** include copies of large third-party codebases.
If you need the optional components below, please clone them locally under `third_party/`.

## Uni-RXN (teacher encoder)

GRG uses Uni-RXN to produce reaction-aware embeddings (CLS / per-node) that are then PCA-whitened and used for representation guidance / alignment.

- Clone the official Uni-RXN repository into `third_party/Uni-RXN/`
- Follow Uni-RXN's installation instructions
- Download the Uni-RXN pretrained checkpoint(s) required by their encoder scripts

## MolecularTransformer (round-trip evaluation, optional)

Some evaluation utilities can optionally use MolecularTransformer for forward/round-trip checking.

- Clone MolecularTransformer into `third_party/MolecularTransformer/`
- Follow its installation / model download instructions

## Notes

- We intentionally keep `third_party/` out of version control.
- Any datasets, checkpoints, logs, embeddings, and sampling outputs should also stay out of git.
