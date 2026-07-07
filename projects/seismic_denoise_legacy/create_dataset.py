"""
================================================================================
 第一阶段 —— 数据工程：Marmousi 合成地震数据采集与滑动窗口切块
================================================================================

 功能概要：
   1. 批量读取 16 炮 Marmousi 合成地震道集（.mat 格式）
   2. 使用滑动窗口将每炮大尺寸道集 (1500×384) 切分为 256×256 的小块
   3. 通过小步长滑动实现数据扩充 (Data Augmentation via dense sliding window)
   4. 将所有小块合并保存为 .npy 二进制格式，供后续 PyTorch Dataset 直接加载

 输入 : mar_01.mat ~ mar_16.mat, 每炮含变量 'label', 形状 (1500, 384)
 输出 : marmousi_clean_patches.npy, 形状 (N, 256, 256), N ≈ 2880

 核心设计决策：
   - patch_size = 256×256：平衡了计算效率与感受野覆盖
   - stride_h = 64, stride_w = 16：在时间方向（h）和道方向（w）使用不同步长，
     因为地震数据在时间方向的冗余度更高，可以跳得更大
   - 所有 16 炮数据合并成一个训练集，不做 shot-level 区分
================================================================================
"""

import numpy as np
import scipy.io as sio
import os


def extract_patches(data, patch_size=(256, 256), stride_h=64, stride_w=16):
    """
    滑动窗口切块函数

    对单炮地震道集做密集滑动窗口采样，将大图切分成固定尺寸的小块。

    参数:
        data : np.ndarray, 形状 (H, W)
            单炮地震记录，H=时间采样点, W=接收道数
        patch_size : tuple (patch_h, patch_w)
            切块尺寸，默认 256×256，与后续 U-Net 输入匹配
        stride_h : int
            时间方向（垂直）的滑动步长。设 64 意味着相邻两个 patch 在时间轴
            上有 256-64=192 行重叠 —— 这提供了大量冗余数据，起到数据增强作用
        stride_w : int
            道方向（水平）的滑动步长。设 16 意味着更密集的水平采样，
            因为道方向只有 384 列，需要更小步长才能切出足够多的块

    返回:
        patches : list of np.ndarray
            每个元素形状为 (patch_h, patch_w) 的二维数组

    原理说明:
        滑动窗口的边界条件：i 从 0 开始，到 H - patch_h 结束（含），步长 stride_h
        对于 1500×384 的输入：
          - 时间方向可切: floor((1500-256)/64) + 1 = 20 个位置
          - 道方向可切:   floor((384-256)/16)  + 1 = 9  个位置
          - 单炮产出:     20 × 9 = 180 个 patch
          - 16 炮总共产出: 16 × 180 = 2880 个 patch
    """
    h, w = data.shape
    patch_h, patch_w = patch_size

    patches = []
    for i in range(0, h - patch_h + 1, stride_h):
        for j in range(0, w - patch_w + 1, stride_w):
            # 从 (i, j) 位置开始，取 patch_h × patch_w 的矩形区域
            patch = data[i: i + patch_h, j: j + patch_w]
            patches.append(patch)
    return patches


# ============================================================================
# 主流程：读取 → 切块 → 保存
# ============================================================================

if __name__ == '__main__':
    # --- 1. 定义输入路径 ---
    # Marmousi 16 炮数据存放目录，文件名格式: mar_01.mat, mar_02.mat, ...
    data_dir = r'C:\Users\10403\Documents\xwechat_files\wxid_qcakvxjk7igj22_4941\msg\file\2026-06\mar'
    all_patches = []  # 用于收集所有炮的所有 patch

    print("开始批量处理 16 炮 Marmousi 数据...")

    # --- 2. 逐炮读取 + 切块 ---
    for i in range(1, 17):
        # 格式化文件名：1 → '01', 10 → '10'
        file_name = f"mar_{i:02d}.mat"
        file_path = os.path.join(data_dir, file_name)

        if os.path.exists(file_path):
            # 2a. 加载 .mat 文件
            # scipy.io.loadmat 返回一个字典，键为 MATLAB 变量名
            mat_contents = sio.loadmat(file_path)

            # 2b. 提取地震数据矩阵
            # 变量名 'label' 是经过 test_data.py 验证后确认的字段名
            # 形状: (1500, 384) — 1500 个时间采样点 × 384 个接收道
            data = mat_contents['label']

            # 2c. 对当前炮做滑动窗口切块
            # patch_size=(256,256) 与后续 U-Net 的输入尺寸严格对齐
            # stride_h=64 意味着时间方向有 75% 重叠 (1 - 64/256)
            # stride_w=16 意味着道方向有 93.75% 重叠 (1 - 16/256) — 极度密集采样
            shot_patches = extract_patches(data,
                                           patch_size=(256, 256),
                                           stride_h=64,
                                           stride_w=16)
            all_patches.extend(shot_patches)

            print(f"-> 成功处理 {file_name}，切出 {len(shot_patches)} 个数据块。")
        else:
            print(f"⚠️ 未找到文件: {file_name}")

    # --- 3. 合并并保存 ---
    # 将列表转为 NumPy 数组
    # 最终形状: (2880, 256, 256) — 2880 个 256×256 的地震数据块
    dataset = np.array(all_patches)

    print("\n" + "=" * 50)
    print(f"所有数据处理完毕！")
    print(f"最终合并后的训练集形状 (Total_Patches, H, W): {dataset.shape}")
    print(f"数据类型: {dataset.dtype}, 内存占用: {dataset.nbytes / 1024**2:.1f} MB")
    print("=" * 50)

    # 保存为高效的 NumPy 二进制格式
    # .npy 格式的优势：
    #   - 无需解析，直接 np.load() 即得数组
    #   - 保留 dtype 信息，后续无需类型转换
    #   - I/O 速度远快于 .mat 或 .csv
    output_filename = 'marmousi_clean_patches.npy'
    np.save(output_filename, dataset)
    print(f"成功将全量干净数据集保存为: {output_filename}")
