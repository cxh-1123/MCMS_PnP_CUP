import warnings

import numpy as np
from PIL import Image
import os
from skimage import io


def add_gaussian_spot(image_sequence, position, tau, sigma=5, initial_intensity=200):
    """
    在图像序列中添加高斯光斑
    
    参数:
    image_sequence: 图像序列 (n, height, width)
    position: 光斑中心位置 (y, x)
    tau: 指数衰减常数
    sigma: 高斯分布标准差
    initial_intensity: 初始强度
    """
    n_frames, height, width = image_sequence.shape
    y, x = position
    
    # 创建坐标网格
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    
    # 计算距离平方
    distance_sq = (yy - y) ** 2 + (xx - x) ** 2
    
    # 创建高斯模板
    gaussian_template = np.exp(-distance_sq / (2 * sigma ** 2))
    
    # 为每一帧应用指数衰减
    for t in range(n_frames):
        intensity = initial_intensity * np.exp(-t / tau)
        image_sequence[t] += gaussian_template * intensity


def generate_fluorescence_sequence(matrix_file, n_frames=30, sampling_percentage=0.005, 
                                  decay_constants=None, sigma=5, initial_intensity=200):
    """
    根据输入矩阵生成荧光图像序列
    
    参数:
    matrix_file: 输入矩阵文件路径 (.npy格式)
    n_frames: 图像序列帧数
    sampling_percentage: 非零元素采样百分比
    decay_constants: 不同值对应的衰减常数
    sigma: 高斯光斑标准差
    initial_intensity: 初始强度
    """
    # 如果未提供衰减常数，则生成带抖动的默认值
    if decay_constants is None:
        decay_constants = {
            1: 5 + np.random.normal(0, np.sqrt(0.2)),
            2: 5 + np.random.normal(0, np.sqrt(0.2)), 
            3: 8 + np.random.normal(0, np.sqrt(0.2))
        }
    
    # 加载矩阵
    A = np.load(matrix_file)
    height, width = A.shape
    
    # 创建图像序列
    image_sequence = np.zeros((n_frames, height, width), dtype=np.float32)
    
    # 获取所有非零元素的位置
    nonzero_positions = np.where(A != 0)
    nonzero_values = A[nonzero_positions]
    
    # 计算需要采样的数量
    total_nonzero = len(nonzero_values)
    sample_count = max(1, int(total_nonzero * sampling_percentage))
    
    # 随机选择指定百分比的非零元素
    indices = np.random.choice(total_nonzero, sample_count, replace=False)
    
    # 获取选中元素的位置和值
    selected_y = nonzero_positions[0][indices]
    selected_x = nonzero_positions[1][indices]
    selected_values = nonzero_values[indices]
    
    # 为每个选中的位置添加光斑
    for y, x, value in zip(selected_y, selected_x, selected_values):
        # 获取对应值的衰减常数
        tau = decay_constants.get(value, 3)  # 默认衰减常数为3
        # 添加光斑
        add_gaussian_spot(image_sequence, (y, x), tau, sigma, initial_intensity)
    
    # 转换为整数类型
    image_sequence = np.clip(image_sequence, 0, 255).astype(np.uint8)
    
    return image_sequence


def main():
    iter = 3000  # 迭代次数
    for i in range(iter):
        # 设置参数
        # matrix_file = 'data/cell/result_matrix_cell.npy'
        # output_file = 'data/cell/cell-3000/fluorescence_sequence_' + str(i + 1) + '.tif'

        matrix_file = 'data/result_matrix_szu.npy'
        output_file = 'data/szu-3000/fluorescence_sequence_' + str(i + 1) + '.tif'

        # 生成带抖动的衰减常数并打印其中一个
        # decay_constants = {
        #     1: 5 + np.random.normal(0, np.sqrt(0.05)),
        #     2: 5 + np.random.normal(0, np.sqrt(0.05)),
        #     3: 8 + np.random.normal(0, np.sqrt(0.05))
        # }

        decay_constants = {
            1: 2,
            2: 5,
            3: 8
        }
        
        # 打印其中一个衰减常数的抖动值（例如值为1的光斑）
        print(f"第{i+1}次循环 - 光斑值为1的衰减常数: {decay_constants[1]:.4f}")

        # 生成图像序列
        image_sequence = generate_fluorescence_sequence(
            matrix_file=matrix_file,
            n_frames=30,
            sampling_percentage=0.0012,
            decay_constants=decay_constants,  # 传递生成的衰减常数
            sigma=5,
            initial_intensity=150
        )

        # 保存为TIFF文件，忽略警告
        warnings.filterwarnings("ignore")
        io.imsave(output_file, image_sequence)
        print(f"图像序列已生成并保存至: {output_file}")
    
    # print(f"图像序列已生成并保存至: {output_file}")
    # print(f"序列形状: {image_sequence.shape}")
    # print(f"数据类型: {image_sequence.dtype}")
    # print(f"最小值: {image_sequence.min()}, 最大值: {image_sequence.max()}")


if __name__ == "__main__":
    # np.random.seed(42)  # 设置随机种子以获得可重复的结果
    main()