import scipy.io as sio
import numpy as np
import tifffile
import os


def save_vgaptv_to_tiff(mat_file_path, output_dir):
    """
    从MAT文件中读取vgaptv张量并保存为TIFF图像序列

    参数:
    mat_file_path: MAT文件路径
    output_dir: 输出TIFF图像序列的目录
    """
    # 检查输入文件是否存在
    if not os.path.exists(mat_file_path):
        raise FileNotFoundError(f"MAT文件 {mat_file_path} 不存在")

    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)

    # 加载MAT文件
    print(f"正在读取文件: {mat_file_path}")
    mat_data = sio.loadmat(mat_file_path)

    # 检查vgaptv是否存在
    if 'vgaptv' not in mat_data:
        raise KeyError("在MAT文件中未找到vgaptv张量")

    # 获取vgaptv张量
    vgaptv = mat_data['vgaptv']
    print(f"vgaptv张量形状: {vgaptv.shape}")
    print(f"vgaptv数据类型: {vgaptv.dtype}")
    print(f"vgaptv值范围: [{vgaptv.min():.6f}, {vgaptv.max():.6f}]")

    # 将负值替换为0
    vgaptv = np.maximum(vgaptv, 0)
    print(f"处理后vgaptv值范围: [{vgaptv.min():.6f}, {vgaptv.max():.6f}]")

    # 检查vgaptv是否为3D张量
    if len(vgaptv.shape) != 3:
        raise ValueError(f"vgaptv张量应该是3D的，实际维度为 {len(vgaptv.shape)}")

    # 转换数据类型为适合TIFF的格式
    # 如果数据是浮点型且在0-1范围内，转换为16位整数
    if np.issubdtype(vgaptv.dtype, np.floating) and vgaptv.max() <= 1.0:
        # 归一化到16位整数范围
        vgaptv = (vgaptv * 65535).astype(np.uint16)
        print("数据已转换为16位无符号整数")
    elif np.issubdtype(vgaptv.dtype, np.floating):
        # 如果数据是浮点型但超出0-1范围，先归一化再转换
        vgaptv = ((vgaptv - vgaptv.min()) / (vgaptv.max() - vgaptv.min()) * 65535).astype(np.uint16)
        print("数据已归一化并转换为16位无符号整数")

    # 保存为TIFF图像序列
    tiff_file_path = os.path.join(output_dir, "vgaptv_sequence.tif")
    
    # 使用tifffile保存3D数组为多页TIFF
    # 确保维度顺序正确：(帧数, 高度, 宽度)
    # 当前vgaptv的形状是(H, W, T)，需要转置为(T, H, W)
    if len(vgaptv.shape) == 3:
        vgaptv_transposed = np.transpose(vgaptv, (2, 0, 1))
    else:
        # 如果不是3D张量，直接使用原始数据
        vgaptv_transposed = vgaptv
    
    tifffile.imwrite(tiff_file_path, vgaptv_transposed)
    
    print(f"成功将vgaptv保存为TIFF图像序列: {tiff_file_path}")
    print(f"图像序列包含 {vgaptv_transposed.shape[0]} 帧，每帧大小 {vgaptv_transposed.shape[1]}x{vgaptv_transposed.shape[2]}")

    # 验证保存的文件
    saved_sequence = tifffile.imread(tiff_file_path)
    print(f"验证保存的序列形状: {saved_sequence.shape}")
    print(f"验证保存的序列数据类型: {saved_sequence.dtype}")
    print(f"验证保存的序列值范围: [{saved_sequence.min()}, {saved_sequence.max()}]")

    return tiff_file_path


def main():
    # 输入MAT文件路径
    mat_file_path = "data/test/CUP/mat/pnpcup_rectangular_fluorescence_decay2_mono_channel.mat"
    
    # 输出TIFF图像序列目录
    output_dir = "data/test/CUP/tiff"
    
    try:
        # 转换并保存
        tiff_file_path = save_vgaptv_to_tiff(mat_file_path, output_dir)
        print("\n转换完成!")
    except Exception as e:
        print(f"转换过程中出现错误: {e}")


if __name__ == "__main__":
    main()