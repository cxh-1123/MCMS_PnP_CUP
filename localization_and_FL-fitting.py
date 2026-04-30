import numpy as np
import tifffile
from scipy import ndimage
from skimage.feature import peak_local_max
from scipy.optimize import curve_fit
from skimage.measure import regionprops, label
from skimage.morphology import closing, square
import matplotlib.pyplot as plt
import os
import random

# 确保所有需要的目录都存在
os.makedirs('results/csv/spot_intensity', exist_ok=True)
os.makedirs('results/csv/fitted', exist_ok=True)
os.makedirs('results/FL_image', exist_ok=True)
os.makedirs('results/localized', exist_ok=True)

INPUT_FILENAME = 'fluorescence_sequence_1_reconstructed_5_channels_weight_mask_120302'
INPUT_PATH = 'results/szu1208-1000/' + INPUT_FILENAME + '.tif'
REFERENCE_IMAGE_PATH = 'results/szu1208-1000/fluorescence_sequence_1_reference_CCD.tif'  # 参考图像用于光斑定位
OUTPUT_PATH = 'results/localized/localized_' + INPUT_FILENAME + '.tif'
INPUT_CSV_PATH = 'results/csv/spot_intensity/' + INPUT_FILENAME + '.csv'
OUTPUT_CSV_PATH = 'results/csv/fitted/fluorescence_lifetime_results_' + INPUT_FILENAME + '.csv'
FL_IMAGE_PATH = 'results/FL_image/fluorescence_lifetime_image_' + INPUT_FILENAME + '.png'
FRAME_INTERVAL = 0.2


def exponential_decay(t, a0, tau):
    """
    指数衰减函数: F(t) = a0 * exp(-t/tau)
    """
    return a0 * np.exp(-t/tau)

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

def detect_circular_spots(reference_image):
    """
    检测高斯分布光斑（使用峰值检测方法）
    
    参数:
    reference_image: 参考图像
    
    返回:
    spots: 光斑中心位置列表 [(y, x), ...]
    """
    print("使用峰值检测方法进行光斑定位...")
    
    # 使用最大强度投影作为参考图像
    if reference_image.ndim > 2:
        ref_img = np.max(reference_image, axis=0)
    else:
        ref_img = reference_image
    
    # 创建一个更敏感的光斑检测方法
    # 使用固定阈值而不是百分位数阈值，以确保检测到弱信号
    threshold = np.percentile(ref_img, 99) * 0.1  # 设置为最大值的10%作为阈值
    
    # 使用峰值检测方法
    coordinates = peak_local_max(ref_img, min_distance=10, threshold_abs=threshold, exclude_border=5)
    
    # 将检测到的光斑位置添加到集合中
    spots = []
    for coord in coordinates:
        spots.append((coord[0], coord[1]))  # (y, x)坐标
        
    print(f"检测到 {len(spots)} 个光斑")
    return spots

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
    print(f"图像序列数据类型: {image_sequence.dtype}")
    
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
    
    # 使用参考图像进行光斑检测（使用适合圆形区域的新方法）
    print("使用参考图像进行光斑定位...")
    all_spots = detect_circular_spots(reference_image)
    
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

def fit_fluorescence_lifetime(spot_intensity_data, num_frames, height, width, frame_interval=0.2):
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
            # 检查是否所有强度值都为0
            if np.all(intensities == 0):
                print(f"光斑 ({y}, {x}) 所有帧强度值均为0，跳过拟合")
                lifetime_results.append({
                    'y': y,
                    'x': x,
                    'a0': 0.0,
                    'tau': 0.0,
                    'r_squared': np.nan,
                    'intensities': intensities,
                    'decay_start_idx': 0
                })
                continue
            
            # 找到衰减起始点
            start_idx = find_decay_start(intensities)
            
            # 截取衰减部分的数据
            decay_intensities = intensities[start_idx:]
            decay_time_points = time_points[start_idx:]
            
            # 如果衰减部分数据太少，跳过拟合
            if len(decay_intensities) < 3:
                print(f"光斑 ({y}, {x}) 衰减数据不足（少于3帧），跳过拟合")
                lifetime_results.append({
                    'y': y,
                    'x': x,
                    'a0': 0.0,
                    'tau': 0.0,
                    'r_squared': np.nan,
                    'intensities': intensities,
                    'decay_start_idx': start_idx
                })
                continue
                
            # 检查衰减部分是否全为0
            if np.all(decay_intensities == 0):
                print(f"光斑 ({y}, {x}) 衰减部分强度值均为0，跳过拟合")
                lifetime_results.append({
                    'y': y,
                    'x': x,
                    'a0': 0.0,
                    'tau': 0.0,
                    'r_squared': np.nan,
                    'intensities': intensities,
                    'decay_start_idx': start_idx
                })
                continue
            
            # 初始猜测值
            a0_guess = np.max(decay_intensities)
            # 确保初始猜测值大于0
            if a0_guess <= 0:
                a0_guess = 1.0
                
            tau_guess = frame_interval * len(decay_intensities) / 3  # 假设衰减到1/3的时间为平均寿命
            # 确保tau_guess大于0
            if tau_guess <= 0:
                tau_guess = frame_interval
                
            # 设置参数边界，防止拟合出无效值
            bounds = ([0, 0.01], [np.inf, 10.0])  # 限制tau在合理范围内
            
            # 进行曲线拟合
            popt, pcov = curve_fit(exponential_decay, decay_time_points, decay_intensities, 
                                 p0=[a0_guess, tau_guess], bounds=bounds, maxfev=10000)
            
            a0_fit, tau_fit = popt
            # 计算拟合误差
            residuals = decay_intensities - exponential_decay(decay_time_points, a0_fit, tau_fit)
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((decay_intensities - np.mean(decay_intensities))**2)
            # 避免除零错误
            if ss_tot == 0:
                r_squared = np.nan
            else:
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
            # 即使拟合失败，也要添加结果记录
            lifetime_results.append({
                'y': y,
                'x': x,
                'a0': 0.0,
                'tau': 0.0,  # 使用默认值
                'r_squared': np.nan,
                'intensities': intensities,
                'decay_start_idx': 0
            })
    
    # 保存拟合结果到CSV文件
    fit_csv_path = OUTPUT_CSV_PATH
    with open(fit_csv_path, 'w') as f:
        f.write("Spot_ID,Y,X,Amplitude,Fluorescence_Lifetime(ns),R_squared,Decay_Start_Frame\n")
        for i, result in enumerate(lifetime_results):
            f.write(f"Spot_{i},{result['y']},{result['x']},{result['a0']:.2f},{result['tau']:.4f},{result['r_squared']:.4f},{result['decay_start_idx']}\n")
    
    print(f"\n拟合结果已保存到: {fit_csv_path}")
    
    # 生成荧光寿命图像
    lifetime_image_path = FL_IMAGE_PATH
    plt.figure(figsize=(10, 8))
    plt.imshow(lifetime_map, cmap='hot', interpolation='nearest', vmin=0, vmax=2)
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
    # 过滤掉没有有效拟合结果的光斑
    valid_results = [r for r in lifetime_results if not np.isnan(r['r_squared']) and r['r_squared'] > 0]
    
    if len(valid_results) < 10:
        sample_results = valid_results
        print(f"有效拟合结果少于10个，将绘制所有 {len(sample_results)} 个光斑的拟合结果")
    else:
        # 随机抽取10个光斑
        sample_results = random.sample(valid_results, 10)
        print("随机抽取10个光斑进行拟合结果可视化")
    
    # 如果没有有效结果，直接返回
    if len(sample_results) == 0:
        print("没有有效的拟合结果可用于可视化")
        return
    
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
        ax.plot(time_points, intensities, label='Original Data', markersize=4)
        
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
        # 过滤掉无效的拟合结果
        valid_lifetimes = [result['tau'] for result in lifetime_results if result['tau'] > 0 and not np.isnan(result['tau'])]
        print(f"\n=== 荧光寿命统计 ===")
        if valid_lifetimes:
            print(f"有效拟合光斑数: {len(valid_lifetimes)}")
            print(f"平均荧光寿命: {np.mean(valid_lifetimes):.4f} ns")
            print(f"荧光寿命标准差: {np.std(valid_lifetimes):.4f} ns")
            print(f"最小荧光寿命: {np.min(valid_lifetimes):.4f} ns")
            print(f"最大荧光寿命: {np.max(valid_lifetimes):.4f} ns")
        else:
            print("没有有效的荧光寿命拟合结果")
        
        # 绘制随机选择的10个光斑的拟合结果
        plot_sample_fits(lifetime_results, num_frames, frame_interval=FRAME_INTERVAL)

if __name__ == "__main__":
    main()