#!/usr/bin/env python
"""
运行采样的便捷脚本
"""
import subprocess
import sys
import os

def main():
    # 设置参数
    checkpoint_path = "checkpoints/retrobridge_25_08_03_58_10/top_1_accuracy/epoch=549_top_1_accuracy=0.570.ckpt"
    config_path = "configs/retrobridge.yaml"
    
    # 检查checkpoint是否存在
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到checkpoint文件 {checkpoint_path}")
        print("请确保checkpoint文件存在于指定路径")
        return
    
    # 检查配置文件是否存在
    if not os.path.exists(config_path):
        print(f"错误: 找不到配置文件 {config_path}")
        print("请确保配置文件存在于指定路径")
        return
    
    # 构建命令
    cmd = [
        sys.executable, "sample_checkpoint.py",
        "--config", config_path,
        "--checkpoint", checkpoint_path,
        "--output_dir", "sampling_results_top500",
        "--n_samples", "100",
        "--batch_size", "16",
        "--device", "gpu",
        "--sampling_seed", "42"
    ]
    
    print("执行命令:", " ".join(cmd))
    print()
    
    # 运行命令
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"运行失败: {e}")
        return
    
    print()
    print("采样完成！结果保存在 sampling_results_top500 目录中")

if __name__ == "__main__":
    main()