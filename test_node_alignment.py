"""
测试节点对应逻辑的正确性
"""
import torch
from torch_geometric.data import Data
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.alignment.pca_utils import prepare_and_cache_embeddings

def test_node_alignment():
    print("=" * 60)
    print("测试节点对应逻辑")
    print("=" * 60)

    # 1. 直接加载已处理的数据集
    print("\n1. 加载已处理的数据集...")
    try:
        from src.data.retrobridge_dataset import RetroBridgeDataset
        train_dataset = RetroBridgeDataset(
            stage='train',
            root='data',
            extra_nodes=True,
            swap=False
        )
        print(f"   ✓ 训练集大小: {len(train_dataset)}")
    except Exception as e:
        print(f"   ❌ 加载数据集失败: {e}")
        return

    # 创建简单的dataloader
    from torch_geometric.loader import DataLoader
    dataloader = DataLoader(train_dataset, batch_size=4, shuffle=False)

    # 2. 加载节点嵌入
    print("\n2. 加载节点嵌入...")
    try:
        embeds = prepare_and_cache_embeddings(
            'embeddings',
            n_components=256,
            force_recompute=False,
            include_nodes=True,
            include_cls=False,
        )
        prod_node_embeddings_train = embeds['prod_nodes_train']
        print(f"   训练集节点嵌入数量: {len(prod_node_embeddings_train)}")
    except Exception as e:
        print(f"   ❌ 加载嵌入失败: {e}")
        return

    # 3. 测试几个样本
    print("\n3. 测试样本的节点对应关系...")
    batch = next(iter(dataloader))

    print(f"   Batch大小: {len(batch.idx)}")
    print(f"   Batch包含的字段: {batch.keys}")

    # 检查 product_order 是否存在
    if not hasattr(batch, 'product_order'):
        print("   ❌ 批次中缺少 'product_order' 字段！")
        print("   请重新生成处理后的数据集。")
        return
    else:
        print("   ✓ 'product_order' 字段存在")

    # 4. 验证几个样本的映射关系
    from torch_geometric.utils import to_dense_batch
    from src.data import utils

    product, p_node_mask = utils.to_dense(
        batch.p_x, batch.p_edge_index, batch.p_edge_attr, batch.batch
    )

    product_order_dense, _ = to_dense_batch(
        batch.product_order.view(-1, 1),
        batch.batch,
        fill_value=-1,
    )
    product_order_dense = product_order_dense.squeeze(-1)

    print("\n4. 验证节点映射关系...")
    num_samples_to_check = min(3, len(batch.idx))

    all_valid = True
    for i in range(num_samples_to_check):
        idx = batch.idx[i].item()

        # 计算有效节点（非dummy节点）
        dummy_indicator = (product.X[i, :, -1] > 0.5).float()
        valid_mask = p_node_mask[i].float() * (1.0 - dummy_indicator)
        num_valid_nodes = int(valid_mask.sum().item())

        # 获取对应的嵌入
        if idx >= len(prod_node_embeddings_train):
            print(f"   样本 {i} (idx={idx}): ❌ 索引超出范围")
            all_valid = False
            continue

        target_tensor = prod_node_embeddings_train[idx]

        # 获取product_order
        mask_positions = valid_mask.nonzero(as_tuple=False).view(-1)
        rdkit_order = product_order_dense[i, mask_positions]

        # 验证
        print(f"\n   样本 {i} (数据集idx={idx}):")
        print(f"     - 有效节点数: {num_valid_nodes}")
        print(f"     - 嵌入维度: {target_tensor.shape}")
        print(f"     - product_order 范围: [{rdkit_order.min().item()}, {rdkit_order.max().item()}]")

        # 检查节点数是否匹配
        if target_tensor.shape[0] != num_valid_nodes:
            print(f"     ❌ 节点数不匹配！嵌入有{target_tensor.shape[0]}个节点，图有{num_valid_nodes}个节点")
            all_valid = False
            continue

        # 检查映射是否完整（排序后应该是连续的0到n-1）
        sorted_order = torch.sort(rdkit_order)[0]
        expected = torch.arange(num_valid_nodes, dtype=torch.long)

        if torch.equal(sorted_order, expected):
            print(f"     ✓ 映射验证通过：排序后的索引为 [0, 1, ..., {num_valid_nodes-1}]")
        else:
            print(f"     ❌ 映射验证失败！")
            print(f"        排序后的索引: {sorted_order.tolist()[:10]}...")
            print(f"        期望的索引: {expected.tolist()[:10]}...")
            all_valid = False

        # 检查是否有负值或越界
        if (rdkit_order < 0).any():
            print(f"     ❌ 发现负索引！")
            all_valid = False
        if rdkit_order.max().item() >= target_tensor.shape[0]:
            print(f"     ❌ 索引越界！最大索引{rdkit_order.max().item()}超过嵌入长度{target_tensor.shape[0]}")
            all_valid = False

    # 5. 总结
    print("\n" + "=" * 60)
    if all_valid:
        print("✓ 节点对应验证通过！所有测试样本的映射关系都正确。")
    else:
        print("❌ 节点对应验证失败！请检查数据集处理或嵌入生成过程。")
    print("=" * 60)

if __name__ == '__main__':
    test_node_alignment()
