import numpy as np
import tifffile
from scipy import ndimage
from skimage.feature import peak_local_max
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import os
import random

# 确保所有需要的目录都存在
os.makedirs('results/csv/spot_intensity', exist_ok=True)
os.makedirs('results/csv/fitted', exist_ok=True)
os.makedirs('results/FL_image', exist_ok=True)
os.makedirs('results/localized', exist_ok=True)

INPUT_FILENAME = 'fluorescence_sequence_120303_sigma=5_reconstructed_5_channels_weight_mask_120302'
INPUT_PATH = 'results/' + INPUT_FILENAME + '.tif'
REFERENCE_IMAGE_PATH = 'results/fluorescence_sequence_120303_sigma=5_reference_CCD.tif'  # 参考图像用于光斑定位
OUTPUT_PATH = 'results/localized/localized_' + INPUT_FILENAME + '.tif'
INPUT_CSV_PATH = 'results/csv/spot_intensity/' + INPUT_FILENAME + '.csv'
OUTPUT_CSV_PATH = 'results/csv/fitted/fluorescence_lifetime_results_' + INPUT_FILENAME + '.csv'
FL_IMAGE_PATH = 'results/FL_image/fluorescence_lifetime_image_' + INPUT_FILENAME + '.png'
FRAME_INTERVAL = 0.2


def exponential_decay(t, a0, tau):
    """
    指数衰减函数: F(t) = a0 * exp(-t/tau)
    """
    return a0 * np.exp(-t / tau)


def find_decay_start(intensities, threshold_ratio=0.1):
    """
    找到荧光衰减的起始点
    通过找到强度达到峰值后开始明显下降的点
    """
    # 找到最大值的位置
    max_idx = np.argmax(intensities)
    max_val = intensities[max_idx]

    # 如果最大值在最后一帧，说明没有衰减过程
    if max_idx == len(intensities) - 1:
        return 0

    # 从最大值位置开始，找到开始明显下降的点
    # 设置一个阈值，当下降到最大值的一定比例时认为开始衰减
    threshold = max_val * threshold_ratio

    # 从最大值位置向后查找
    for i in range(max_idx, len(intensities)):
        if intensities[i] < max_val - threshold:
            return max_idx

    # 如果没有找到明显的下降，就从最大值开始
    return max_idx


def process_fluorescence_images():
    # 读取图像序列
    input_path = INPUT_PATH
    reference_image_path = REFERENCE_IMAGE_PATH

    print(f"正在读取图像文件: {input_path}")
    print(f"正在读取参考图像文件用于光斑定位: {reference_image_path}")

    # 检查文件是否存在
    if not os.path.exists(input_path):
        print(f"错误: 文件 {input_path} 不存在")
        return None, None, None, None

    if not os.path.exists(reference_image_path):
        print(f"错误: 参考图像文件 {reference_image_path} 不存在")
        return None, None, None, None

    # 读取TIFF图像序列
    image_sequence = tifffile.imread(input_path)
    reference_image = tifffile.imread(reference_image_path)

    print(f"图像序列形状: {image_sequence.shape}")
    print(f"参考图像形状: {reference_image.shape}")

    # 确保图像是3D数组 (帧数, 高度, 宽度)
    if image_sequence.ndim == 3:
        num_frames, height, width = image_sequence.shape
    elif image_sequence.ndim == 4:
        # 如果是RGBA或RGB格式，取第一个通道
        num_frames, height, width, _ = image_sequence.shape
        image_sequence = image_sequence[:, :, :, 0]
    else:
        raise ValueError("不支持的图像格式")

    # 确保参考图像与序列图像尺寸一致
    if reference_image.ndim == 3:
        ref_height, ref_width = reference_image.shape[1], reference_image.shape[2]
    elif reference_image.ndim == 2:
        ref_height, ref_width = reference_image.shape
        # 如果参考图像是二维的，扩展为三维
        reference_image = np.expand_dims(reference_image, axis=0)
    else:
        raise ValueError("不支持的参考图像格式")

    if ref_height != height or ref_width != width:
        print(f"警告: 参考图像尺寸({ref_height}x{ref_width})与序列图像尺寸({height}x{width})不匹配")

    print(f"帧数: {num_frames}, 图像尺寸: {height} x {width}")

    # 使用参考图像进行光斑检测
    # 创建一个更敏感的光斑检测方法
    # 使用固定阈值而不是百分位数阈值，以确保检测到弱信号
    threshold = np.percentile(reference_image, 99) * 0.1  # 设置为最大值的10%作为阈值

    # 存储所有检测到的光斑位置
    all_spots = set()

    # 使用参考图像的最大强度投影进行光斑检测
    print("使用参考图像进行光斑定位...")
    if reference_image.shape[0] > 1:
        max_projection = np.max(reference_image, axis=0)
    else:
        max_projection = reference_image[0]

    # 使用较宽松的参数检测光斑
    coordinates = peak_local_max(max_projection, min_distance=10, threshold_abs=threshold, exclude_border=5)

    # 将检测到的光斑位置添加到集合中
    for coord in coordinates:
        all_spots.add((coord[0], coord[1]))  # (y, x)坐标

    print(f"总共检测到 {len(all_spots)} 个不同的光斑位置")

    # 创建输出图像序列
    output_sequence = np.zeros_like(image_sequence)