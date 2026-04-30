import numpy as np
import tifffile
from scipy import ndimage
from skimage.feature import peak_local_max
from scipy.optimize import curve_fit
from skimage.filters import gaussian
import matplotlib.pyplot as plt
import os
import random

# 确保所有需要的目录都存在
os.makedirs('results/csv/spot_intensity', exist_ok=True)
os.makedirs('results/csv/fitted', exist_ok=True)
os.makedirs('results/FL_image', exist_ok=True)
os.makedirs('results/localized', exist_ok=True)

INPUT_FILENAME = 'fluorescence_sequence_szu_1203_reconstructed_5_channels_weight_mask_120302'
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


def refine_spot_positions(reference_image, initial_spots, window_size=15):
    """
    通过高斯拟合精炼光斑位置，避免一个光斑被识别为多个中心点

    参数:
    reference_image: 参考图像
    initial_spots: 初始检测到的光斑位置列表
    window_size: 用于局部拟合的窗口大小

    返回:
    refined_spots: 精炼后的光斑位置列表
    """
    print("正在进行光斑位置精炼...")

    # 使用最大强度投影作为参考图像
    if reference_image.ndim > 2:
        ref_img = np.max(reference_image, axis=0)
    else:
        ref_img = reference_image

    refined_spots = []
    removed_count = 0

    # 对于每个初始检测到的光斑
    for y, x in initial_spots:
        # 提取局部区域
        half_window = window_size // 2
        y_min = max(0, y - half_window)
        y_max = min(ref_img.shape[0], y + half_window + 1)
        x_min = max(0, x - half_window)
        x_max = min(ref_img.shape[1], x + half_window + 1)

        local_region = ref_img[y_min:y_max, x_min:x_max]

        # 如果局部区域太小，则跳过
        if local_region.shape[0] < 5 or local_region.shape[1] < 5:
            refined_spots.append((y, x))
            continue

        # 检查是否是局部最大值
        local_max_y, local_max_x = np.unravel_index(np.argmax(local_region), local_region.shape)

        # 将相对坐标转换为绝对坐标
        absolute_y = y_min + local_max_y
        absolute_x = x_min + local_max_x

        # 如果计算得到的中心与原坐标相同，则保留
        # 否则，用计算得到的更精确中心替换
        refined_spots.append((absolute_y, absolute_x))

    # 去除过于接近的点（同一光斑被多次识别）
    filtered_spots = []
    min_distance = 20  # 最小光斑间距

    for y, x in refined_spots:
        is_duplicate = False
        for fy, fx in filtered_spots:
            # 计算欧几里得距离
            distance = np.sqrt((y - fy) ** 2 + (x - fx) ** 2)
            if distance < min_distance:
                is_duplicate = True
                removed_count += 1
                break

        if not is_duplicate:
            filtered_spots.append((y, x))

    print(
        f"光斑精炼完成，原始光斑数: {len(initial_spots)}, 精炼后光斑数: {len(filtered_spots)}, 合并重复光斑数: {removed_count}")
    return filtered_spots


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
    threshold = np.percentile(reference_image, 99) * 0.2  # 降低阈值以检测更多光斑

    # 存储所有检测到的光斑位置
    all_spots = []

    # 使用参考图像的最大强度投影进行光斑检测
    print("使用参考图像进行光斑定位...")
    if reference_image.shape[0] > 1:
        max_projection = np.max(reference_image, axis=0)
    else:
        max_projection = reference_image[0]

    # 显示max_projection图像
    plt.imshow(max_projection, cmap='gray')
    plt.show()

    # 使用较小的最小距离参数检测光斑，稍后再过滤
    coordinates = peak_local_max(max_projection, min_distance=3, threshold_abs=threshold, exclude_border=5)

    # 将检测到的光斑位置添加到列表中
    for coord in coordinates:
        all_spots.append((coord[0], coord[1]))  # (y, x)坐标

    print(f"初步检测到 {len(all_spots)} 个光斑位置")

    # 精炼光斑位置，去除重复检测
    all_spots = refine_spot_positions(reference_image, all_spots, window_size=15)

    print(f"精炼后总共 {len(all_spots)} 个光斑位置")

    # 创建输出图像序列
    output_sequence = np.zeros_like(image_sequence)

    # 记录每个光斑在所有时间点的强度
    spot_intensity_data = {}

    # 对每个检测到的光斑中心，在所有帧中记录其强度（使用图像序列中的值）
    for i, (y, x) in enumerate(all_spots):
        # 获取该位置在所有帧中的强度值（从图像序列中获取，而非参考图像）
        intensity_values = image_sequence[:, y, x]
        spot_intensity_data[(y, x)] = intensity_values

        # 在输出序列中设置这些点
        for frame_idx in range(num_frames):
            output_sequence[frame_idx, y, x] = intensity_values[frame_idx]

    # 保存结果
    output_path = OUTPUT_PATH
    tifffile.imwrite(output_path, output_sequence)
    print(f"处理完成，结果已保存到: {output_path}")
    print(f"输出序列形状: {output_sequence.shape}")

    # 同时保存强度数据到CSV文件，便于进一步分析
    csv_path = INPUT_CSV_PATH
    with open(csv_path, 'w') as f:
        # 写入表头
        f.write("Spot_ID,Y,X")
        for frame_idx in range(num_frames):
            f.write(f",Frame_{frame_idx}")
        f.write("\n")

        # 写入每个光斑的数据
        for i, ((y, x), intensities) in enumerate(spot_intensity_data.items()):
            f.write(f"Spot_{i},{y},{x}")
            for intensity in intensities:
                f.write(f",{intensity}")
            f.write("\n")

    print(f"光斑强度数据已保存到: {csv_path}")

    # 显示一些统计信息
    print("\n=== 处理统计信息 ===")
    print(f"总光斑数量: {len(all_spots)}")
    print(f"帧数: {num_frames}")
    print(f"图像尺寸: {height} x {width}")

    # 计算平均光斑强度曲线
    if all_spots:
        mean_intensities = np.zeros(num_frames)
        for intensities in spot_intensity_data.values():
            mean_intensities += intensities
        mean_intensities /= len(all_spots)

        print(f"平均初始强度: {mean_intensities[0]:.2f}")
        print(f"平均最终强度: {mean_intensities[-1]:.2f}")
        print(f"强度衰减率: {(mean_intensities[0] - mean_intensities[-1]) / mean_intensities[0] * 100:.2f}%")

    return spot_intensity_data, num_frames, height, width


def fit_fluorescence_lifetime(spot_intensity_data, num_frames, height, width, frame_interval=0.1):
    """
    对所有光斑点进行荧光寿命拟合

    参数:
    spot_intensity_data: 光斑强度数据字典
    num_frames: 帧数
    height, width: 图像尺寸
    frame_interval: 帧时间间隔(ns)，默认为0.1ns
    """
    print("\n=== 荧光寿命拟合 ===")
    print(f"帧时间间隔: {frame_interval} ns")

    # 创建时间轴
    time_points = np.arange(num_frames) * frame_interval

    # 存储拟合结果
    lifetime_results = []
    lifetime_map = np.zeros((height, width))  # 用于生成荧光寿命图像

    # 对每个光斑进行拟合
    for (y, x), intensities in spot_intensity_data.items():
        try:
            # 找到衰减起始点
            start_idx = find_decay_start(intensities)

            # 截取衰减部分的数据
            decay_intensities = intensities[start_idx:]
            decay_time_points = time_points[start_idx:]

            # 如果衰减部分数据太少，跳过拟合
            if len(decay_intensities) < 3:
                print(f"光斑 ({y}, {x}) 衰减数据不足，跳过拟合")
                continue

            # 初始猜测值
            a0_guess = np.max(decay_intensities)
            tau_guess = frame_interval * len(decay_intensities) / 3  # 假设衰减到1/3的时间为平均寿命

            # 进行曲线拟合
            popt, pcov = curve_fit(exponential_decay, decay_time_points, decay_intensities,
                                   p0=[a0_guess, tau_guess], maxfev=10000)

            a0_fit, tau_fit = popt
            # 计算拟合误差
            residuals = decay_intensities - exponential_decay(decay_time_points, a0_fit, tau_fit)
            ss_res = np.sum(residuals ** 2)
            ss_tot = np.sum((decay_intensities - np.mean(decay_intensities)) ** 2)
            r_squared = 1 - (ss_res / ss_tot)

            lifetime_results.append({
                'y': y,
                'x': x,
                'a0': a0_fit,
                'tau': tau_fit,  # 荧光寿命
                'r_squared': r_squared,
                'intensities': intensities,
                'decay_start_idx': start_idx
            })

            # 在寿命图像中记录该点的寿命值
            lifetime_map[y, x] = tau_fit

            print(f"光斑 ({y}, {x}): 荧光寿命 = {tau_fit:.4f} ns, R² = {r_squared:.4f}, 起始帧 = {start_idx}")

        except Exception as e:
            print(f"光斑 ({y}, {x}) 拟合失败: {e}")

    # 保存拟合结果到CSV文件
    fit_csv_path = OUTPUT_CSV_PATH
    with open(fit_csv_path, 'w') as f:
        f.write("Spot_ID,Y,X,Amplitude,Fluorescence_Lifetime(ns),R_squared,Decay_Start_Frame\n")
        for i, result in enumerate(lifetime_results):
            f.write(
                f"Spot_{i},{result['y']},{result['x']},{result['a0']:.2f},{result['tau']:.4f},{result['r_squared']:.4f},{result['decay_start_idx']}\n")

    print(f"\n拟合结果已保存到: {fit_csv_path}")

    # 生成荧光寿命图像
    lifetime_image_path = FL_IMAGE_PATH
    plt.figure(figsize=(10, 8))
    plt.imshow(lifetime_map, cmap='hot', interpolation='nearest', vmin=0, vmax=3)
    plt.colorbar(label='Fluorescence Lifetime (ns)')
    plt.title('Fluorescence Lifetime Image')
    plt.xlabel('X')
    plt.ylabel('Y')

    # 在图像上标记检测到的光斑点
    for result in lifetime_results:
        y, x = result['y'], result['x']
        plt.plot(x, y)

    plt.savefig(lifetime_image_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"荧光寿命图像已保存到: {lifetime_image_path}")

    return lifetime_results, lifetime_map


def plot_sample_fits(lifetime_results, num_frames, frame_interval=0.1):
    """
    随机抽取10个荧光点，绘制它们的强度衰减分布和拟合曲线
    """
    if len(lifetime_results) < 10:
        sample_results = lifetime_results
        print(f"总光斑数少于10个，将绘制所有 {len(sample_results)} 个光斑的拟合结果")
    else:
        # 随机抽取10个光斑
        sample_results = random.sample(lifetime_results, 10)
        print("随机抽取10个光斑进行拟合结果可视化")

    # 创建时间轴
    time_points = np.arange(num_frames) * frame_interval

    # 创建子图 (2行5列)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle('Fluorescence Decay and Fitting Curves for 10 Sample Spots', fontsize=16)

    # 展平axes数组以便于访问
    axes = axes.flatten()

    # 对每个抽样的光斑绘制强度衰减和拟合曲线
    for i, result in enumerate(sample_results):
        ax = axes[i]
        y, x = result['y'], result['x']
        intensities = result['intensities']
        decay_start_idx = result['decay_start_idx']
        a0_fit = result['a0']
        tau_fit = result['tau']
        r_squared = result['r_squared']

        # 绘制原始数据点
        ax.plot(time_points, intensities, 'bo', label='Original Data', markersize=4)

        # 绘制用于拟合的衰减部分
        decay_time_points = time_points[decay_start_idx:]
        decay_intensities = intensities[decay_start_idx:]
        ax.plot(decay_time_points, decay_intensities, 'ro', label='Fitted Data', markersize=4)

        # 绘制拟合曲线
        fitted_curve = exponential_decay(decay_time_points, a0_fit, tau_fit)
        ax.plot(decay_time_points, fitted_curve, 'r-', label=f'Fitted Curve', linewidth=2)

        # 标记衰减起始点
        ax.axvline(x=time_points[decay_start_idx], color='g', linestyle='--',
                   label=f'Decay Start (frame {decay_start_idx})')

        # 设置子图标题和标签
        ax.set_title(f'Spot ({y}, {x})\nτ = {tau_fit:.4f} ns, R² = {r_squared:.4f}')
        ax.set_xlabel('Time (ns)')
        ax.set_ylabel('Intensity')
        ax.grid(True, alpha=0.3)
        ax.legend()

    # 隐藏多余的子图（如果有）
    for i in range(len(sample_results), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.show()


def main():
    # 处理荧光图像序列
    spot_intensity_data, num_frames, height, width = process_fluorescence_images()

    # 检查是否有数据要处理
    if spot_intensity_data is None:
        print("没有数据要处理，程序退出。")
        return

    # 进行荧光寿命拟合 (帧时间间隔设为0.1ns)
    lifetime_results, lifetime_map = fit_fluorescence_lifetime(
        spot_intensity_data, num_frames, height, width, frame_interval=FRAME_INTERVAL)

    # 显示统计信息
    if lifetime_results:
        lifetimes = [result['tau'] for result in lifetime_results]
        print(f"\n=== 荧光寿命统计 ===")
        print(f"平均荧光寿命: {np.mean(lifetimes):.4f} ns")
        print(f"荧光寿命标准差: {np.std(lifetimes):.4f} ns")
        print(f"最小荧光寿命: {np.min(lifetimes):.4f} ns")
        print(f"最大荧光寿命: {np.max(lifetimes):.4f} ns")

        # 绘制随机选择的10个光斑的拟合结果
        plot_sample_fits(lifetime_results, num_frames, frame_interval=FRAME_INTERVAL)


if __name__ == "__main__":
    main()