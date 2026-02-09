#!/usr/bin/env python
"""
使用指定 checkpoint 在测试集前 N 条数据上进行采样的脚本，支持多卡并行。
"""
import argparse
import math
import multiprocessing as mp
import os
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from rdkit import Chem
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader as GeoDataLoader
from tqdm import tqdm

from src.alignment.pca_utils import prepare_and_cache_embeddings
from src.analysis.rdkit_functions import build_molecule
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.features.extra_features import ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.frameworks.markov_bridge import MarkovBridge
from src.frameworks.noise_schedule import PredefinedNoiseScheduleDiscrete, InterpolationTransition
from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
from src.metrics.sampling_metrics import SamplingMolecularMetrics
from src.utils import disable_rdkit_logging, parse_yaml_config, set_deterministic
import pytorch_lightning as pl


def parse_device_list(devices: str):
    """Parse comma-separated GPU ids to a list of ints."""
    if devices is None:
        return []
    return [int(d.strip()) for d in devices.split(',') if d.strip()]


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


def resolve_test_csv_path(args, data_root: str) -> str:
    test_csv = getattr(args, 'test_csv', None)
    if test_csv:
        return os.path.expandvars(os.path.expanduser(test_csv))
    return os.path.join(data_root, f'{args.dataset}_test.csv')


def create_model_from_args(args, config, dataset_infos, datamodule, extra_features, domain_features):
    """创建模型实例，参考 train.py 的实现。"""

    experiment = f"{args.model}_{args.dataset}"
    chains_dir = os.path.join(args.logs, f'{args.dataset}_chains')
    graphs_dir = os.path.join(args.logs, f'{args.dataset}_graphs')
    checkpoints_dir = args.checkpoints
    os.makedirs(chains_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    if config['transition'] is None:
        noise_schedule = PredefinedNoiseScheduleDiscrete(
            noise_schedule=config['diffusion_noise_schedule'],
            timesteps=config['diffusion_steps']
        )
        transition = InterpolationTransition(
            x_classes=dataset_infos.output_dims['X'],
            e_classes=dataset_infos.output_dims['E'],
            y_classes=dataset_infos.output_dims['y']
        )
    else:
        transition = config['transition']

    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    sampling_metrics = SamplingMolecularMetrics(
        dataset_infos, datamodule.train_smiles)

    visualization_tools = None

    model = MarkovBridge(
        experiment_name=experiment,
        chains_dir=chains_dir,
        graphs_dir=graphs_dir,
        checkpoints_dir=checkpoints_dir,
        diffusion_steps=config['diffusion_steps'],
        diffusion_noise_schedule=config['diffusion_noise_schedule'],
        transition=transition,
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        n_layers=config['n_layers'],
        hidden_mlp_dims=config['hidden_mlp_dims'],
        hidden_dims=config['hidden_dims'],
        lambda_train=config['lambda_train'],
        dataset_infos=dataset_infos,
        train_metrics=train_metrics,
        sampling_metrics=sampling_metrics,
        visualization_tools=visualization_tools,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config['use_context'],
        log_every_steps=config['log_every_steps'],
        sample_every_val=config['sample_every_val'],
        samples_to_generate=config['samples_to_generate'],
        samples_to_save=config['samples_to_save'],
        samples_per_input=config['samples_per_input'],
        chains_to_save=config['chains_to_save'],
        number_chain_steps_to_save=config['number_chain_steps_to_save'],
        fix_product_nodes=config['fix_product_nodes'],
        node_alignment_layer=config.get('node_alignment_layer', 2),
        embeddings_dir=getattr(args, 'embeddings_dir', 'embeddings'),
        loss_type=config['loss_type'],
    )

    return model


def run_sampling_job(args, torch_device, start_idx, end_idx, worker_suffix=None, worker_output=None):
    """在指定设备上采样指定区间的数据并写出结果。"""
    print(f"使用设备: {torch_device}，处理样本区间 [{start_idx}, {end_idx})")

    # 多卡多进程时，务必在子进程里设置 current CUDA device。
    # 否则某些未显式指定 device 的张量会默认落在 cuda:0，导致跨卡索引/计算报错。
    if isinstance(torch_device, str) and torch_device.startswith("cuda:"):
        try:
            torch.cuda.set_device(int(torch_device.split(":", 1)[1]))
        except Exception:
            pass

    data_root = os.path.join(args.data, args.dataset)
    checkpoint_name = os.path.basename(args.checkpoint).replace('.ckpt', '')

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    suffix = worker_suffix if worker_suffix else None
    output_file = f'{checkpoint_name}_top{args.sample_limit}_{args.n_samples}samples'
    if suffix:
        output_file += f'_{suffix}'
    output_file += '.csv'
    output_path = worker_output or os.path.join(output_dir, output_file)

    print(f"采样结果将保存到: {output_path}")

    if isinstance(args.config, str):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        with open(args.config.name, 'r') as f:
            config = yaml.safe_load(f)

    print("正在准备数据模块...")
    datamodule = RetroBridgeDataModule(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_nodes=args.extra_nodes,
        evaluation=False,
        swap=args.swap,
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)

    extra_features = ExtraFeatures(config['extra_features'], dataset_infos)
    domain_features = ExtraMolecularFeatures(dataset_infos=dataset_infos)
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config['use_context'],
    )

    print(f"Output dims: {dataset_infos.output_dims}")

    print("正在创建模型...")
    model = create_model_from_args(
        args, config, dataset_infos, datamodule, extra_features, domain_features)

    print("正在加载checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=torch_device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(torch_device)
    model.eval()

    if args.skip_alignment_score:
        prod_embeddings = None
        alignment_mlp2 = None
    else:
        prod_embeddings = ensure_test_embeddings(
            args.embeddings_dir).to(torch_device)
        alignment_mlp2 = model.alignment_mlp2.to(torch_device)

    model.visualization_tools = None
    model.T = args.n_steps if args.n_steps is not None else config['diffusion_steps']

    worker_seed = args.sampling_seed + start_idx
    set_deterministic(worker_seed)

    test_csv_path = resolve_test_csv_path(args, data_root)
    print(f"正在加载测试数据: {test_csv_path}")
    test_df = pd.read_csv(test_csv_path)
    test_df = test_df.head(args.sample_limit)
    limit_end = min(end_idx, len(test_df))
    if start_idx >= limit_end:
        print(f"区间 [{start_idx}, {end_idx}) 超出可用数据范围，跳过。")
        return output_path

    print(f"本进程使用了 {limit_end - start_idx} 条测试数据")

    test_dataset = datamodule.test_dataloader().dataset
    subset_indices = list(range(start_idx, limit_end))
    subset = Subset(test_dataset, subset_indices)
    dataloader = GeoDataLoader(
        subset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    all_results = []

    for batch_idx, data in enumerate(tqdm(dataloader, desc=f"处理批次[{start_idx},{limit_end})")):
        bs = len(data.batch.unique())
        sample_indices = data.idx.cpu()
        data = data.to(torch_device)

        for sample_idx in tqdm(range(args.n_samples), desc=f"批次 {batch_idx+1} 采样", leave=False):
            outputs = model.sample_batch(
                data=data,
                batch_id=batch_idx,
                batch_size=bs,
                save_final=0,
                keep_chain=0,
                number_chain_steps_to_save=1,
                sample_idx=sample_idx,
                save_true_reactants=True,
                use_one_hot=args.use_one_hot,
            )
            pred_molecule_list, true_molecule_list, products_list, _, nlls, ells, trajectories = outputs
            final_y_reps = trajectories[:, 0, 1, :].detach()

            for mol_idx in range(bs):
                prod_idx = int(sample_indices[mol_idx])
                if prod_idx >= limit_end:
                    continue

                product_mol = build_molecule(
                    products_list[mol_idx][0],
                    products_list[mol_idx][1],
                    dataset_infos.atom_decoder
                )
                product_smi = Chem.MolToSmiles(product_mol)

                true_mol, true_n_dummy_atoms = build_molecule(
                    true_molecule_list[mol_idx][0],
                    true_molecule_list[mol_idx][1],
                    dataset_infos.atom_decoder,
                    return_n_dummy_atoms=True
                )
                true_smi = Chem.MolToSmiles(true_mol)

                pred_mol, n_dummy_atoms = build_molecule(
                    pred_molecule_list[mol_idx][0],
                    pred_molecule_list[mol_idx][1],
                    dataset_infos.atom_decoder,
                    return_n_dummy_atoms=True
                )
                pred_smi = Chem.MolToSmiles(pred_mol)

                if prod_embeddings is not None:
                    prod_emb = prod_embeddings[prod_idx].unsqueeze(0)
                    reactant_y_rep = final_y_reps[mol_idx].unsqueeze(
                        0).to(torch_device)
                    aligned_reactant_emb = F.normalize(
                        alignment_mlp2(reactant_y_rep), dim=-1, eps=1e-8)
                    similarity_score = F.cosine_similarity(
                        aligned_reactant_emb, prod_emb, dim=-1).item()
                else:
                    similarity_score = None

                row = test_df.iloc[prod_idx]
                result = {
                    'id': row['id'],
                    'class': row['class'],
                    'sample_idx': sample_idx,
                    'product': product_smi,
                    'pred': pred_smi,
                    'true': true_smi,
                    'score': similarity_score,
                    'true_n_atoms': RetroBridgeDatasetInfos.max_n_dummy_nodes - true_n_dummy_atoms,
                    'pred_n_atoms': RetroBridgeDatasetInfos.max_n_dummy_nodes - n_dummy_atoms,
                    'nll': nlls[mol_idx],
                    'ell': ells[mol_idx],
                }
                all_results.append(result)

        if all_results:
            df = pd.DataFrame(all_results)
            df.to_csv(output_path, index=False)
            print(f"已保存 {len(all_results)} 条结果到 {output_path}")

    print(f"采样完成！总共生成了 {len(all_results)} 条样本")
    print(f"结果保存在: {output_path}")
    return output_path


def dispatch_sampling(args):
    """根据设备数量调度单卡或多卡采样，并合并结果。"""
    data_root = os.path.join(args.data, args.dataset)
    test_csv_path = resolve_test_csv_path(args, data_root)
    print(f"读取测试CSV: {test_csv_path}")
    test_df = pd.read_csv(test_csv_path)
    test_df = test_df.head(args.sample_limit)
    total_items = len(test_df)
    if total_items == 0:
        raise RuntimeError("测试集为空，无法采样。")

    # 先在主进程准备/缓存 embeddings，避免子进程并行重复生成
    if args.prepare_embeddings:
        try:
            prepare_and_cache_embeddings(
                args.embeddings_dir, n_components=64, force_recompute=False)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"准备 embeddings 失败: {exc}. 请先确保 embeddings 目录下存在所需的 Uni-RXN 原始输出，"
                "或提前在训练阶段生成对应的 rxn_encoded_* 文件。"
            )

    if args.device != 'gpu':
        run_sampling_job(args, 'cpu', 0, total_items)
        return

    device_ids = parse_device_list(args.devices)
    if not device_ids:
        device_ids = list(range(torch.cuda.device_count()))
    if not device_ids:
        raise RuntimeError("未检测到可用的GPU。")

    total_items = min(total_items, args.sample_limit)
    chunk = math.ceil(total_items / len(device_ids))

    if len(device_ids) == 1 or chunk == total_items:
        torch_device = f'cuda:{device_ids[0]}'
        run_sampling_job(args, torch_device, 0, total_items)
        return

    mp.set_start_method('spawn', force=True)
    processes = []
    worker_outputs = []
    checkpoint_name = os.path.basename(args.checkpoint).replace('.ckpt', '')

    for rank, dev_id in enumerate(device_ids):
        start = rank * chunk
        end = min(total_items, (rank + 1) * chunk)
        if start >= end:
            continue
        suffix = f'gpu{dev_id}'
        output_file = f'{checkpoint_name}_top{args.sample_limit}_{args.n_samples}samples_{suffix}.csv'
        output_path = os.path.join(args.output_dir, output_file)
        worker_outputs.append(output_path)
        p = mp.Process(
            target=run_sampling_job,
            args=(args, f'cuda:{dev_id}', start, end, suffix, output_path),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    merged = []
    for path in worker_outputs:
        if os.path.exists(path):
            merged.append(pd.read_csv(path))
        else:
            print(f"警告: 未找到子进程输出文件 {path}")

    if merged:
        final_df = pd.concat(merged, ignore_index=True)
        final_path = os.path.join(
            args.output_dir,
            f"{checkpoint_name}_top{args.sample_limit}_{args.n_samples}samples.csv"
        )
        final_df.to_csv(final_path, index=False)
        print(f"合并完成，保存到: {final_path}")
    else:
        print("未找到子进程输出，无法合并。")


if __name__ == '__main__':
    disable_rdkit_logging()
    parser = argparse.ArgumentParser(description='使用指定 checkpoint 进行采样')

    # 配置文件
    parser.add_argument('--config', type=argparse.FileType(mode='r'), required=True,
                        help='配置文件路径')

    # 基本参数
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='checkpoint 文件路径')
    parser.add_argument('--output_dir', type=str, default='sampling_results',
                        help='输出目录')
    parser.add_argument('--data', type=str, default='datasets',
                        help='数据根目录')
    parser.add_argument('--dataset', type=str, default='uspto50k',
                        help='数据集名称')
    parser.add_argument('--test_csv', type=str, default=None,
                        help='可选：指定测试集 CSV 路径，覆盖默认的 <data>/<dataset>/<dataset>_test.csv')
    parser.add_argument('--model', type=str, default='RetroBridge',
                        help='模型名称')
    parser.add_argument('--logs', type=str, default='logs',
                        help='日志目录')
    parser.add_argument('--checkpoints', type=str, default='checkpoints',
                        help='checkpoint 目录')
    parser.add_argument('--embeddings_dir', type=str, default='embeddings',
                        help='Embedding 文件目录')

    # 模型参数
    parser.add_argument('--extra_nodes', type=int, default=10,
                        help='额外的虚拟节点数')
    parser.add_argument('--swap', action='store_true',
                        help='是否交换产物和反应物')
    parser.add_argument('--use_one_hot', action='store_true',
                        help='是否使用 one-hot 编码')

    # 采样参数
    parser.add_argument('--n_samples', type=int, default=100,
                        help='每条数据的采样次数')
    parser.add_argument('--n_steps', type=int, default=None,
                        help='扩散步数')
    parser.add_argument('--sampling_seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--sample_limit', type=int, default=500,
                        help='仅使用测试集前多少条数据')
    parser.add_argument('--prepare_embeddings', action='store_true', default=False,
                        help='是否在采样前先准备/缓存 embeddings（建议只在主进程执行一次）。默认 False，假定 embeddings 已就绪。')
    parser.add_argument('--skip_alignment_score', action='store_true', default=False,
                        help='跳过产物-反应物对齐相似度计算，避免依赖 embeddings 目录的 PCA/CLS 文件。')

    # 运行参数
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader 工作进程数')
    parser.add_argument('--device', type=str, default='gpu', choices=['cpu', 'gpu'],
                        help='使用的设备')
    parser.add_argument('--devices', type=str, default='',
                        help='用于采样的 GPU id，逗号分隔，如 "0,1,2,3"，留空则使用全部可见 GPU')

    args = parse_yaml_config(parser.parse_args())

    dispatch_sampling(args)
