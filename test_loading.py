#!/usr/bin/env python
"""
测试模型加载的简单脚本
"""
import sys
import os

def main():
    # 设置参数
    checkpoint_path = "checkpoints/retrobridge_25_08_03_58_10/top_1_accuracy/epoch=549_top_1_accuracy=0.570.ckpt"
    config_path = "configs/retrobridge.yaml"
    
    # 检查文件是否存在
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到checkpoint文件 {checkpoint_path}")
        return
    
    if not os.path.exists(config_path):
        print(f"错误: 找不到配置文件 {config_path}")
        return
    
    # 检查embeddings目录
    embeddings_dir = "embeddings"
    if not os.path.exists(embeddings_dir):
        print(f"错误: 找不到embeddings目录 {embeddings_dir}")
        print("请确保以下文件存在：")
        print("  - embeddings/rxn_encoded_prod_uspto50k_train.pt")
        print("  - embeddings/rxn_encoded_react_tensor.pt")
        return
    
    # 检查必需的embedding文件
    prod_embed = os.path.join(embeddings_dir, "rxn_encoded_prod_uspto50k_train.pt")
    react_embed = os.path.join(embeddings_dir, "rxn_encoded_react_tensor.pt")
    
    if not os.path.exists(prod_embed):
        print(f"错误: 找不到文件 {prod_embed}")
        return
    
    if not os.path.exists(react_embed):
        print(f"错误: 找不到文件 {react_embed}")
        return
    
    print("所有必需文件都存在，可以尝试运行采样脚本")
    print()
    print("运行命令：")
    print("python run_sampling.py")

if __name__ == "__main__":
    main()