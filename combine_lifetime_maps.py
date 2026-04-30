import numpy as np
import tifffile
import os
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max
from scipy.optimize import curve_fit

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
    spot_data: 以光斑位置为键，(tau, r_squared)为值的字典
    image_shape: 图像形状(高度, 宽度)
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
    
    # 存储光斑数据: {(y, x): (tau, r_squared)}
    spot_data = {}
    
    # 对每个光斑进行荧光寿命拟合
    for y, x in spots:
        tau, r_squared = fit_fluorescence_lifetime(image_sequence, y, x, frame_interval)
        if not np.isnan(r_squared) and r_squared > 0:
            spot_data[(y, x)] = (tau, r_squared)
    
    return spot_data, (height, width)

def combine_lifetime_data(input_directory, frame_interval=0.2):
    """
    处理目录中的所有TIFF文件并合并其光斑寿命数据
    
    参数:
    input_directory: 包含TIFF文件的目录
    frame_interval: 帧间时间间隔(ns)
    
    返回:
    combined_data: 以光斑位置为键，寿命值列表为值的字典
    image_shape: 图像形状(高度, 宽度)
    """
    # 查找目录中的所有TIFF文件
    tiff_files = [f for f in os.listdir(input_directory) if f.endswith('.tif')]
    
    if not tiff_files:
        raise ValueError(f"在目录中未找到TIFF文件: {input_directory}")
    
    print(f"找到 {len(tiff_files)} 个TIFF文件")
    
    # 存储合并数据的字典: {(y, x): [tau_values]}
    combined_data = {}
    image_shape = None
    
    # 处理每个TIFF文件
    for tiff_file in tiff_files:
        file_path = os.path.join(input_directory, tiff_file)
        try:
            spot_data, shape = process_tiff_file(file_path, frame_interval)
            
            # 从第一个文件存储图像形状
            if image_shape is None:
                image_shape = shape
            
            # 将光斑数据添加到合并字典中
            for (y, x), (tau, r_squared) in spot_data.items():
                if (y, x) not in combined_data:
                    combined_data[(y, x)] = []
                combined_data[(y, x)].append(tau)
                
        except Exception as e:
            print(f"处理文件 {tiff_file} 时出错: {e}")
    
    return combined_data, image_shape

def generate_lifetime_image(combined_data, image_shape):
    """
    从合并数据生成寿命图像
    
    参数:
    combined_data: 以光斑位置为键，寿命值列表为值的字典
    image_shape: 图像形状(高度, 宽度)
    
    返回:
    lifetime_image: 包含寿命值的2D数组
    """
    height, width = image_shape
    lifetime_image = np.zeros((height, width))
    
    # 对于每个光斑，计算平均寿命并在图像中放置
    for (y, x), tau_values in combined_data.items():
        if 0 <= y < height and 0 <= x < width:
            avg_tau = np.mean(tau_values)
            lifetime_image[y, x] = avg_tau
    
    return lifetime_image

def save_lifetime_image(lifetime_image, output_path):
    """
    保存带颜色条的寿命图像
    
    参数:
    lifetime_image: 包含寿命值的2D数组
    output_path: 保存图像的路径
    """
    # 创建指定大小的图形
    plt.figure(figsize=(10, 8))
    
    # 创建掩码以标识没有荧光点的位置（原始值为0的位置）
    mask = (lifetime_image == 0)
    
    # 创建修改后的图像，将0值替换为NaN，以便在colormap中用特殊颜色表示
    display_image = lifetime_image.astype(float)
    display_image[mask] = np.nan
    
    # 显示寿命图像，使用更好的colormap，避免0值显示为黑色
    im = plt.imshow(display_image, cmap='viridis', interpolation='nearest', vmin=1, vmax=6)
    
    # 添加颜色条
    cbar = plt.colorbar(im)
    cbar.set_label('Fluorescence lifetime (ns)', rotation=270, labelpad=20)
    
    # 对于没有荧光点的位置（即NaN值位置），显示为黑色背景
    # 通过在顶部绘制黑色区域来实现
    bg = np.zeros_like(lifetime_image)  # 黑色背景
    bg[~mask] = np.nan  # 只在无荧光点的位置显示黑色
    plt.imshow(bg, cmap='gray', interpolation='nearest', vmin=0, vmax=1)
    
    # 设置标题和标签
    # plt.title('Fluorescence Lifetime Image')
    # plt.xlabel('X')
    # plt.ylabel('Y')
    plt.xticks([])
    plt.yticks([])
    
    # 以高分辨率保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    # plt.savefig(output_path, dpi=100)
    plt.close()
    
    print(f"寿命图像已保存到: {output_path}")

def main():
    """
    主函数：处理所有TIFF文件并生成合并的寿命图像
    """
    # 定义输入目录和输出文件
    input_directory = 'results/szu-3000'  # 'results/szu1208-1000'  'results/cell-3000'  'results/RT-3000'
    output_file = 'results/combined_fluorescence_lifetime_image_szu-3000.png'
    
    # 如果目录不存在则创建
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # 处理所有TIFF文件并合并数据
    combined_data, image_shape = combine_lifetime_data(input_directory, frame_interval=0.4)
    
    if not combined_data:
        print("在任何TIFF文件中都未找到有效的光斑数据")
        return
    
    print(f"已处理 {len(combined_data)} 个唯一的光斑位置")
    
    # 生成寿命图像
    lifetime_image = generate_lifetime_image(combined_data, image_shape)
    
    # 保存带颜色条的寿命图像
    save_lifetime_image(lifetime_image, output_file)
    
    # 打印统计数据
    valid_lifetimes = [np.mean(tau_values) for tau_values in combined_data.values() if len(tau_values) > 0]
    if valid_lifetimes:
        print(f"\n=== 寿命统计 ===")
        print(f"光斑数量: {len(valid_lifetimes)}")
        print(f"平均寿命: {np.mean(valid_lifetimes):.4f} ns")
        print(f"寿命标准差: {np.std(valid_lifetimes):.4f} ns")
        print(f"最小寿命: {np.min(valid_lifetimes):.4f} ns")
        print(f"最大寿命: {np.max(valid_lifetimes):.4f} ns")

if __name__ == "__main__":
    main()