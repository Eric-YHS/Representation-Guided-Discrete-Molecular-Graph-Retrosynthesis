# 使用说明

本脚本用于使用指定的checkpoint在测试集前500条数据进行采样，每条数据采样100次。

## 准备工作

1. 确保checkpoint文件存在于以下位置：
   ```
   checkpoints/retrobridge_25_08_03_58_10/top_1_accuracy/epoch=549_top_1_accuracy=0.570.ckpt
   ```

2. 如果checkpoint文件在其他位置，请修改`run_sampling.py`中的`checkpoint_path`变量。

## 运行采样

### 方法一：使用便捷脚本（推荐）
```bash
python run_sampling.py
```

### 方法二：直接运行采样脚本
```bash
python sample_checkpoint_v2.py \
    --config configs/retrobridge.yaml \
    --checkpoint checkpoints/retrobridge_25_08_03_58_10/top_1_accuracy/epoch=549_top_1_accuracy=0.570.ckpt \
    --output_dir sampling_results_top500 \
    --n_samples 100 \
    --batch_size 16 \
    --device gpu \
    --sampling_seed 42
```

## 参数说明

- `--config`: 配置文件路径（必需）
- `--checkpoint`: checkpoint文件路径（必需）
- `--output_dir`: 输出目录（默认：sampling_results_top500）
- `--n_samples`: 每条数据的采样次数（默认：100）
- `--batch_size`: 批次大小（默认：16）
- `--device`: 使用的设备，cpu或gpu（默认：gpu）
- `--sampling_seed`: 随机种子（默认：42）
- `--n_steps`: 扩散步数（从配置文件读取，默认为None）
- `--extra_nodes`: 额外的虚拟节点数（从配置文件读取）

## 输出格式

采样结果将保存为CSV文件，包含以下列：
- `id`: 原始数据ID
- `class`: 反应类别
- `sample_idx`: 采样索引（0-99）
- `product`: 产物分子SMILES
- `pred`: 预测的反应物SMILES
- `true`: 真实的反应物SMILES
- `score`: 采样得分
- `true_n_atoms`: 真实分子原子数
- `pred_n_atoms`: 预测分子原子数
- `nll`: 负对数似然
- `ell`: 扩散损失

## 注意事项

1. 确保已安装所有依赖：`pip install -r requirements.txt`
2. 如果使用GPU，确保CUDA可用
3. 采样过程可能需要较长时间，取决于GPU性能
4. 结果会实时保存，可以随时中断查看已生成的结果