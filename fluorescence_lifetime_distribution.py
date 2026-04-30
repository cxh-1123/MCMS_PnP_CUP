import numpy as np
import tifffile
import os
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max
from scipy.optimize import curve_fit
import pandas as pd

def exponential_decay(t, a0, tau):
    """
    指数衰减函数: F(t) = a0 * exp(-t/tau)
    """
    return a0 * np.exp(-t/tau)

def find_decay_start(intensities, threshold_ratio=0.1):
    """
    找到荧光衰减的起始点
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

def detect_spots(reference_image):
    """
    检测高斯分布光斑（使用峰值检测方法）
    
    参数:
    reference_image: 参考图像
    
    返回:
    spots: 光斑中心位置列表 [(y, x), ...]
    """
    # 使用最大强度投影作为参考图像
    if reference_image.ndim > 2:
        ref_img = np.max(reference_image, axis=0)
    else:
        ref_img = reference_image
    
    # 计算阈值为99%分位数强度值的10%
    threshold = np.percentile(ref_img, 99) * 0.1
    
    # 使用峰值检测方法
    coordinates = peak_local_max(ref_img, min_distance=10, threshold_abs=threshold, exclude_border=5)
    
    # 转换为元组列表
    spots = [(coord[0], coord[1]) for coord in coordinates]
    
    return spots

def fit_fluorescence_lifetime(image_sequence, y, x, frame_interval=0.2):
    """
    对特定光斑进行荧光寿命拟合
    
    参数:
    image_sequence: 图像序列 (帧数, 高度, 宽度)
    y, x: 光斑坐标
    frame_interval: 帧间时间间隔(ns)
    
    返回:
    tau: 荧光寿命(ns)
    r_squared: 判定系数
    """
    # 获取所有帧中该位置的强度值
    intensities = image_sequence[:, y, x]
    
    # 检查是否所有强度值都为0
    if np.all(intensities == 0):
        return 0.0, np.nan
    
    # 创建时间点
    time_points = np.arange(len(intensities)) * frame_interval
    
    try:
        # 找到衰减起始点
        start_idx = find_decay_start(intensities)
        
        # 提取衰减部分的数据
        decay_intensities = intensities[start_idx:]
        decay_time_points = time_points[start_idx:]
        
        # 如果衰减部分数据太少，跳过拟合
        if len(decay_intensities) < 3:
            return 0.0, np.nan
            
        # 检查衰减部分是否全为0
        if np.all(decay_intensities == 0):
            return 0.0, np.nan
        
        # 初始猜测值
        a0_guess = np.max(decay_intensities)
        if a0_guess <= 0:
            a0_guess = 1.0
            
        tau_guess = frame_interval * len(decay_intensities) / 3
        if tau_guess <= 0:
            tau_guess = frame_interval
            
        # 设置参数边界，防止拟合出无效值
        bounds = ([0, 0.01], [np.inf, 10.0])
        
        # 进行曲线拟合
        popt, pcov = curve_fit(exponential_decay, decay_time_points, decay_intensities, 
                             p0=[a0_guess, tau_guess], bounds=bounds, maxfev=10000)
        
        a0_fit, tau_fit = popt
        
        # 计算R平方
        residuals = decay_intensities - exponential_decay(decay_time_points, a0_fit, tau_fit)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((decay_intensities - np.mean(decay_intensities))**2)
        
        if ss_tot == 0:
            r_squared = np.nan
        else:
            r_squared = 1 - (ss_res / ss_tot)
            
        return tau_fit, r_squared
        
    except Exception as e:
        return 0.0, np.nan

def process_tiff_file(file_path, frame_interval=0.2):
    """
    处理单个TIFF文件以提取光斑位置和寿命
    
    参数:
    file_path: TIFF文件路径
    frame_interval: 帧间时间间隔(ns)
    
    返回:
    lifetime_values: 所有有效荧光点的寿命值列表
    """
    print(f"正在处理文件: {file_path}")
    
    # 读取TIFF图像序列
    image_sequence = tifffile.imread(file_path)
    
    # 确保图像是3D数组(帧数, 高度, 宽度)
    if image_sequence.ndim == 4:
        # 如果是RGBA或RGB格式，取第一个通道
        image_sequence = image_sequence[:, :, :, 0]
    elif image_sequence.ndim != 3:
        raise ValueError("不支持的图像格式")
    
    num_frames, height, width = image_sequence.shape
    print(f"图像序列形状: {image_sequence.shape}")
    
    # 使用图像序列本身进行光斑检测
    spots = detect_spots(image_sequence)
    print(f"检测到 {len(spots)} 个光斑")
    
    # 存储所有寿命值
    lifetime_values = []
    
    # 对每个光斑进行荧光寿命拟合
    for i, (y, x) in enumerate(spots):
        tau, r_squared = fit_fluorescence_lifetime(image_sequence, y, x, frame_interval)
        if not np.isnan(r_squared) and r_squared > 0 and tau > 0:
            lifetime_values.append(tau)
            if (i + 1) % 50 == 0:  # 每处理50个光斑打印一次进度
                print(f"已处理 {i + 1}/{len(spots)} 个光斑")
    
    return lifetime_values

def analyze_lifetime_distribution(input_directory, frame_interval=0.2, bins=50, output_prefix='lifetime_analysis'):
    """
    分析目录中所有TIFF文件的荧光寿命分布
    
    参数:
    input_directory: 包含TIFF文件的目录
    frame_interval: 帧间时间间隔(ns)
    bins: 直方图的bin数量
    output_prefix: 输出文件前缀
    """
    # 查找目录中的所有TIFF文件
    tiff_files = [f for f in os.listdir(input_directory) if f.lower().endswith(('.tif', '.tiff'))]
    
    if not tiff_files:
        raise ValueError(f"在目录中未找到TIFF文件: {input_directory}")
    
    print(f"找到 {len(tiff_files)} 个TIFF文件")
    
    # 存储所有寿命值
    all_lifetime_values = []
    
    # 处理每个TIFF文件
    for tiff_file in tiff_files:
        file_path = os.path.join(input_directory, tiff_file)
        try:
            lifetime_values = process_tiff_file(file_path, frame_interval)
            all_lifetime_values.extend(lifetime_values)
            print(f"文件 {tiff_file} 包含 {len(lifetime_values)} 个有效荧光点")
                
        except Exception as e:
            print(f"处理文件 {tiff_file} 时出错: {e}")
    
    if not all_lifetime_values:
        print("在任何TIFF文件中都未找到有效的荧光点数据")
        return
    
    print(f"总共找到 {len(all_lifetime_values)} 个有效荧光点")
    
    # 统计寿命分布
    lifetime_values_array = np.array(all_lifetime_values)
    
    # 创建直方图
    plt.figure(figsize=(8, 6))
    counts, bins_edges, patches = plt.hist(lifetime_values_array, bins=bins, 
                                          color='skyblue', edgecolor='black', alpha=0.7)
    
    # 设置图表标题和标签
    plt.xlim(0.0, 5.0)
    plt.title('Fluorescence Lifetime Distribution', fontsize=16)
    plt.xlabel('Fluorescence Lifetime (ns)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息到图例
    mean_lifetime = np.mean(lifetime_values_array)
    std_lifetime = np.std(lifetime_values_array)
    plt.text(0.7, 0.9, f'Mean: {mean_lifetime:.3f} ns\nStd: {std_lifetime:.3f} ns\nTotal: {len(lifetime_values_array)} spots', 
             transform=plt.gca().transAxes, fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 保存直方图
    hist_output_path = f'{output_prefix}_histogram.png'
    plt.savefig(hist_output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"直方图已保存到: {hist_output_path}")
    
    # 保存数据文件，可以在Origin中直接读取
    data_output_path = f'{output_prefix}_lifetime_data.txt'
    
    # 创建数据框用于保存
    df = pd.DataFrame({
        'Lifetime (ns)': lifetime_values_array
    })
    
    # 保存为制表符分隔的文本文件（Origin可直接读取）
    df.to_csv(data_output_path, sep='\t', index=False)
    
    print(f"数据文件已保存到: {data_output_path}")
    
    # 也可以保存为Origin兼容的格式（带列标题）
    with open(data_output_path, 'w', encoding='utf-8') as f:
        f.write("Lifetime (ns)\n")  # Origin可识别的列标题
        for value in lifetime_values_array:
            f.write(f"{value}\n")
    
    # 打印统计摘要
    print(f"\n=== 寿命分布统计 ===")
    print(f"总荧光点数: {len(lifetime_values_array)}")
    print(f"平均寿命: {mean_lifetime:.4f} ns")
    print(f"寿命标准差: {std_lifetime:.4f} ns")
    print(f"最小寿命: {np.min(lifetime_values_array):.4f} ns")
    print(f"最大寿命: {np.max(lifetime_values_array):.4f} ns")
    print(f"中位数寿命: {np.median(lifetime_values_array):.4f} ns")
    
    return lifetime_values_array

def main():
    """
    主函数：分析所有TIFF文件中荧光点的寿命分布
    """
    # 定义输入目录和输出文件前缀
    input_directory = 'results/szu-3000'  # 根据需要修改路径 'results/cell-3000-tv'
    output_prefix = 'results/lifetime_distribution_szu-3000'
    
    # 如果目录不存在则创建
    os.makedirs(os.path.dirname(output_prefix), exist_ok=True)
    
    # 分析寿命分布
    lifetime_values = analyze_lifetime_distribution(
        input_directory, 
        frame_interval=0.4,
        bins=50, 
        output_prefix=output_prefix
    )

if __name__ == "__main__":
    main()