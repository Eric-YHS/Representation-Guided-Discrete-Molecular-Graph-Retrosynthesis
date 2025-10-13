import argparse
import os
import pickle
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from rdkit import Chem

from src.utils import disable_rdkit_logging, parse_yaml_config, set_deterministic
from src.analysis.rdkit_functions import build_molecule
from src.frameworks.markov_bridge import MarkovBridge
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.metrics.molecular_metrics_discrete import DummyTrainMolecularMetricsDiscrete
from src.metrics.sampling_metrics import DummySamplingMolecularMetrics

from src.alignment.pca_utils import prepare_and_cache_embeddings


def ensure_test_embeddings(emb_dir: str) -> torch.Tensor:
    cached_path = os.path.join(emb_dir, 'prod_64_test.pt')
    if os.path.exists(cached_path):
        return torch.load(cached_path, map_location='cpu')

    pca_path = os.path.join(emb_dir, 'pca_prod.pkl')
    raw_path = os.path.join(emb_dir, 'rxn_encoded_prod_uspto50k_test.pt')
    if not os.path.exists(pca_path):
        raise FileNotFoundError(
            f"Missing PCA model file '{pca_path}'. Run prepare_and_cache_embeddings before sampling.")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Missing raw product embeddings '{raw_path}'.")

    with open(pca_path, 'rb') as handle:
        pca_prod = pickle.load(handle)

    raw_embeddings = torch.load(raw_path, map_location='cpu').numpy()
    transformed = pca_prod.transform(raw_embeddings)
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    transformed = transformed / (norms + 1e-8)
    tensor = torch.from_numpy(transformed).float()
    torch.save(tensor, cached_path)
    return tensor


def select_product_embeddings(mode: str, cached: Dict[str, torch.Tensor], emb_dir: str) -> torch.Tensor:
    if mode == 'train':
        return cached['prod_train']
    if mode == 'val':
        return cached['prod_val']
    if mode == 'test':
        return ensure_test_embeddings(emb_dir)
    raise ValueError(f"Unsupported mode '{mode}'. Use train, val, or test.")


def build_model(args, dataset_infos, datamodule):
    model_kwargs = {
        'chains_dir': os.path.join(args.logs, 'chains'),
        'graphs_dir': os.path.join(args.logs, 'graphs'),
        'checkpoints_dir': args.checkpoints,
        'transition': getattr(args, 'transition', None),
        'dataset_infos': dataset_infos,
        'train_metrics': DummyTrainMolecularMetricsDiscrete(),
        'sampling_metrics': DummySamplingMolecularMetrics(),
        'visualization_tools': None,
        'extra_features': args.extra_features,
        'domain_features': args.domain_features,
        'log_every_steps': getattr(args, 'log_every_steps', None),
        'sample_every_val': getattr(args, 'sample_every_val', None),
        'samples_to_generate': getattr(args, 'samples_to_generate', None),
        'samples_to_save': getattr(args, 'samples_to_save', None),
        'samples_per_input': getattr(args, 'samples_per_input', None),
        'chains_to_save': getattr(args, 'chains_to_save', None),
        'number_chain_steps_to_save': getattr(args, 'number_chain_steps_to_save', 1),
    }

    model = MarkovBridge.load_from_checkpoint(
        args.checkpoint, map_location=args.torch_device, strict=False, **model_kwargs
    )
    model.eval().to(args.torch_device)
    if args.n_steps:
        model.T = args.n_steps
    return model


def prepare_runtime_args(args):
    config_args = parse_yaml_config(
        argparse.Namespace(config=open(args.config, 'r')))
    for key, value in vars(args).items():
        if value is not None:
            setattr(config_args, key, value)
        elif not hasattr(config_args, key):
            setattr(config_args, key, value)
    return config_args


def create_datamodule(args):
    datamodule = RetroBridgeDataModule(
        data_root=os.path.join(args.data, args.dataset),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_nodes=args.extra_nodes,
        evaluation=True,
        swap=args.swap,
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)

    extra_features = ExtraFeatures(
        args.extra_features, dataset_info=dataset_infos) if args.extra_features is not None else DummyExtraFeatures()
    domain_features = ExtraMolecularFeatures(
        dataset_infos=dataset_infos) if args.extra_molecular_features else DummyExtraFeatures()

    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=args.use_context,
    )

    args.extra_features = extra_features
    args.domain_features = domain_features

    return datamodule, dataset_infos


def main(raw_args):
    args = prepare_runtime_args(raw_args)
    args.torch_device = torch.device(args.device)

    set_deterministic(args.sampling_seed)

    datamodule, dataset_infos = create_datamodule(args)
    cached_embeddings = prepare_and_cache_embeddings(
        args.embeddings_dir, n_components=64, force_recompute=False)
    prod_embeddings = select_product_embeddings(
        args.mode, cached_embeddings, args.embeddings_dir).to(args.torch_device)

    model = build_model(args, dataset_infos, datamodule)
    alignment_mlp2 = model.alignment_mlp2.to(args.torch_device)

    dataloader = datamodule.test_dataloader(
    ) if args.mode == 'test' else datamodule.val_dataloader()

    checkpoint_name = os.path.basename(args.checkpoint).replace('.ckpt', '')
    os.makedirs(args.output_dir, exist_ok=True)
    table_name = f"{checkpoint_name}_mode={args.mode}_n={args.n_samples}_seed={args.sampling_seed}_reranked.csv"
    table_path = os.path.join(args.output_dir, table_name)

    all_results = []
    group_size = args.n_samples
    max_batches = getattr(args, 'limit_batches', None)
    max_items = getattr(args, 'limit_items', None)
    if max_batches is not None and max_items is not None:
        raise ValueError(
            'limit_batches and limit_items cannot be set at the same time.')

    written = 0

    for batch_idx, data in enumerate(tqdm(dataloader, desc='Processing batches')):
        if max_batches is not None and batch_idx >= max_batches:
            break

        data = data.to(args.torch_device)
        bs = len(data.batch.unique())

        batch_groups_mols = []
        batch_groups_final_y = []
        ground_truth = []
        input_products = []

        for sample_idx in range(group_size):
            outputs = model.sample_batch(
                data=data,
                batch_id=batch_idx,
                batch_size=bs,
                keep_chain=0,
                number_chain_steps_to_save=1,
                save_final=0,
                sample_idx=sample_idx,
                save_true_reactants=True,
                use_one_hot=False,
            )
            pred_molecule_list, true_molecule_list, products_list, _, nlls, ells, trajectories = outputs
            batch_groups_mols.append(pred_molecule_list)
            final_y_reps = trajectories[:, 0, 1, :].detach().cpu()
            batch_groups_final_y.append(final_y_reps)

            if sample_idx == 0:
                ground_truth.extend(true_molecule_list)
                input_products.extend(products_list)

        original_indices = data.idx.cpu()

        bs_to_write = bs
        if max_items is not None:
            remaining = max(0, max_items - written)
            if remaining == 0:
                break
            bs_to_write = min(bs, remaining)

        for mol_idx in range(bs_to_write):
            true_mol_data = ground_truth[mol_idx]
            product_mol_data = input_products[mol_idx]

            true_mol_rdkit, _ = build_molecule(
                true_mol_data[0], true_mol_data[1], dataset_infos.atom_decoder, return_n_dummy_atoms=True
            )
            true_smi = Chem.MolToSmiles(
                true_mol_rdkit) if true_mol_rdkit else 'INVALID'

            product_mol_rdkit = build_molecule(
                product_mol_data[0], product_mol_data[1], dataset_infos.atom_decoder
            )
            product_smi = Chem.MolToSmiles(
                product_mol_rdkit) if product_mol_rdkit else 'INVALID'

            prod_idx = original_indices[mol_idx]
            prod_emb = prod_embeddings[prod_idx].unsqueeze(0)

            for sample_idx in range(group_size):
                pred_mol_data = batch_groups_mols[sample_idx][mol_idx]
                pred_mol_rdkit, _ = build_molecule(
                    pred_mol_data[0], pred_mol_data[1], dataset_infos.atom_decoder, return_n_dummy_atoms=True
                )
                pred_smi = Chem.MolToSmiles(
                    pred_mol_rdkit) if pred_mol_rdkit else 'INVALID'

                reactant_y_rep = batch_groups_final_y[sample_idx][mol_idx].unsqueeze(
                    0).to(args.torch_device)
                aligned_reactant_emb = F.normalize(
                    alignment_mlp2(reactant_y_rep), dim=-1, eps=1e-8)
                similarity_score = F.cosine_similarity(
                    aligned_reactant_emb, prod_emb.to(args.torch_device), dim=-1).item()

                all_results.append({
                    'product': product_smi,
                    'pred': pred_smi,
                    'true': true_smi,
                    'score': similarity_score,
                })
                written += 1

        if max_items is not None and written >= max_items:
            break

    pd.DataFrame(all_results).to_csv(table_path, index=False)
    print(f'Saved {len(all_results)} rows to {table_path}')


if __name__ == '__main__':
    disable_rdkit_logging()
    parser = argparse.ArgumentParser(
        description='Sample with RetroBridge and rank predictions using alignment scores.')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the model checkpoint.')
    parser.add_argument('--config', type=str, default='configs/retrobridge.yaml',
                        help='Path to the base YAML config.')
    parser.add_argument('--output_dir', type=str,
                        default='samples_reranked', help='Directory for CSV outputs.')
    parser.add_argument('--data', type=str, default='data',
                        help='Root directory containing datasets.')
    parser.add_argument('--dataset', type=str,
                        default='uspto50k', help='Dataset name.')
    parser.add_argument('--logs', type=str, default='logs',
                        help='Directory for logs.')
    parser.add_argument('--checkpoints', type=str,
                        default='checkpoints', help='Directory for checkpoints.')
    parser.add_argument('--embeddings_dir', type=str, default='embeddings',
                        help='Directory containing embedding files.')
    parser.add_argument('--n_samples', type=int, default=10,
                        help='Number of samples per product.')
    parser.add_argument('--mode', type=str, default='test',
                        choices=['train', 'val', 'test'], help='Dataset split to sample.')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for sampling.')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of dataloader workers.')
    parser.add_argument('--n_steps', type=int, default=500,
                        help='Number of diffusion steps.')
    parser.add_argument('--sampling_seed', type=int,
                        default=42, help='Random seed used for sampling.')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available()
                        else 'cpu', help='Device for inference.')
    parser.add_argument('--extra_nodes', type=int, default=10)
    parser.add_argument('--swap', action='store_true')
    parser.add_argument('--use_context', action='store_true')
    parser.add_argument('--extra_features', default=None)
    parser.add_argument('--extra_molecular_features', action='store_true')
    parser.add_argument('--transition', default=None)
    parser.add_argument('--log_every_steps', type=int, default=None)
    parser.add_argument('--sample_every_val', type=int, default=None)
    parser.add_argument('--samples_to_generate', type=int, default=None)
    parser.add_argument('--samples_to_save', type=int, default=None)
    parser.add_argument('--samples_per_input', type=int, default=None)
    parser.add_argument('--chains_to_save', type=int, default=None)
    parser.add_argument('--number_chain_steps_to_save', type=int, default=1)
    parser.add_argument('--limit_batches', type=int, default=None)
    parser.add_argument('--limit_items', type=int, default=None)

    parsed_args = parser.parse_args()
    main(parsed_args)
