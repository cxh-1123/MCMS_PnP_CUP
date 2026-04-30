import numpy as np
import matplotlib.pyplot as plt
from skimage import io
import torch


def generate_numpy_randoms(n, low, high, dtype='int'):
    """使用NumPy生成随机数组"""
    if dtype == 'int':
        return np.random.randint(low, high + 1, n)
    else:
        return np.random.uniform(low, high, n)


def add_spot(image_sequence, position, start, tau, sigma, initial_intensity):
    """在视野中添加荧光光斑"""
    y, x = np.meshgrid(np.arange(image_sequence.shape[1]), np.arange(image_sequence.shape[2]))
    y = y - position[0]
    x = x - position[1]
    # 创建高斯分布模板 (空间分布)
    distance_sq = y ** 2 + x ** 2
    gaussian_template = np.exp(-distance_sq / (2 * sigma ** 2))
    # 生成每帧图像
    for t in range(start, image_sequence.shape[0]):
        # 计算当前帧的强度 (指数衰减)
        intensity = initial_intensity * np.exp(-(t - start) / tau)

        # 应用强度到高斯模板
        current_frame = gaussian_template * intensity

        # 转换为8位灰度图像 (0-255范围)
        current_frame = np.clip(current_frame, 0, 255).astype(np.uint16)

        # 存储到图像序列
        image_sequence[t] += current_frame


def sc_imaging(image_sequence):
    (depth, height, width) = image_sequence.shape
    image = np.zeros((depth + height - 1, width), dtype=np.uint16)
    for i in range(depth):
        image[i: height + i][:] += image_sequence[i]
    return image


def main():
    num_frames = 30  # 帧数
    image_size = 256  # 图像尺寸 (正方形)
    sigma = 5  # 高斯分布的标准差 (控制光斑半径)
    initial_intensity = 200  # 初始强度 (0-255)
    decay_constant = 5  # 指数衰减常数 (控制衰减速度)

    image_sequence = np.zeros((num_frames, image_size, image_size), dtype=np.uint16)

    n_spots = 50
    y_spots = generate_numpy_randoms(n_spots, 0, 256, dtype='int')
    x_spots = generate_numpy_randoms(n_spots, 0, 256, dtype='int')
    start_frames = generate_numpy_randoms(n_spots, 0, 0, dtype='int')

    for i in range(n_spots):
        add_spot(image_sequence, (y_spots[i], x_spots[i]), start_frames[i], decay_constant, sigma,
                 initial_intensity)

    image = sc_imaging(image_sequence)

    # 保存为TIFF序列 (可选)
    io.imsave('fluorescence_decay2.tif', image_sequence)
    io.imsave('SC_FL2.tif', image)




if __name__ == '__main__':
    main()
