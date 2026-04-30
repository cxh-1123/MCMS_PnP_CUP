import numpy as np
import cv2
import tifffile
import os
from pathlib import Path

def convert_tif_to_mp4(tif_file_path, mp4_file_path, fps=10, resize_factor=1.0):
    """
    将 TIFF 图像序列文件转换为 MP4 视频文件
    
    参数:
    tif_file_path: TIFF 文件路径
    mp4_file_path: 输出的 MP4 文件路径
    fps: 视频帧率 (默认10)
    resize_factor: 图像缩放因子 (默认1.0，不缩放)
    """
    # 读取 TIFF 图像序列
    print(f"正在读取 TIFF 文件: {tif_file_path}")
    image_sequence = tifffile.imread(tif_file_path)
    
    print(f"原始图像序列维度: {image_sequence.shape}")
    
    # 检查图像维度并适当调整
    if image_sequence.ndim == 3:
        # 检查维度顺序，如果是 (frames, height, width) 格式
        if image_sequence.shape[0] <= min(image_sequence.shape[1], image_sequence.shape[2]):
            # 转换为 (height, width, frames) 格式
            image_sequence = np.transpose(image_sequence, (1, 2, 0))
            print(f"图像序列维度已调整为: {image_sequence.shape} (height, width, frames)")
        else:
            # 已经是 (height, width, frames) 格式
            print(f"图像序列维度: {image_sequence.shape} (height, width, frames)")
    elif image_sequence.ndim != 3:
        raise ValueError("不支持的图像维度，请检查 TIFF 文件格式")
    
    # 正确提取维度信息
    height, width, num_frames = image_sequence.shape
    print(f"图像序列信息: {num_frames} 帧, {height} 高, {width} 宽")
    
    # 确保输出目录存在
    output_dir = Path(mp4_file_path).parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 归一化图像数据到 0-255 范围
    if image_sequence.dtype != np.uint8:
        # 如果是浮点型数据 (0-1 范围)
        if image_sequence.max() <= 1.0:
            image_sequence = (image_sequence * 255).astype(np.uint8)
        # 如果是整型数据
        else:
            # 归一化到 0-255 范围
            image_sequence = ((image_sequence - image_sequence.min()) / 
                             (image_sequence.max() - image_sequence.min()) * 255).astype(np.uint8)
    
    # 计算缩放后的尺寸
    new_width = int(width * resize_factor)
    new_height = int(height * resize_factor)
    
    if resize_factor != 1.0:
        print(f"图像将被缩放为: {new_height} 高, {new_width} 宽")
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(mp4_file_path, fourcc, fps, (new_width, new_height), isColor=False)
    
    if not video_writer.isOpened():
        raise RuntimeError(f"无法创建视频文件: {mp4_file_path}")
    
    # 写入每一帧到视频
    print("正在转换图像序列到视频...")
    for i in range(num_frames):
        # 获取当前帧
        frame = image_sequence[:, :, i]  # 注意这里要正确索引帧
        
        # 如果需要缩放
        if resize_factor != 1.0:
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        
        # 写入帧到视频
        video_writer.write(frame)
        
        # 显示进度
        if (i + 1) % 10 == 0 or (i + 1) == num_frames:
            print(f"已处理 {i + 1}/{num_frames} 帧")
    
    # 释放视频写入器
    video_writer.release()
    
    # 获取文件大小
    file_size = os.path.getsize(mp4_file_path) / (1024 * 1024)  # 转换为 MB
    
    print(f"成功将 {tif_file_path} 转换为 {mp4_file_path}")
    print(f"视频信息: {new_width}x{new_height}, {num_frames} 帧, {fps} FPS, {file_size:.2f} MB")

def main():
    # 输入 TIFF 文件路径
    tif_file_path = "results/fluorescence_decay2_5_channels_reconstructed_iter_30_5sigma=1to20_5_channels_111401.tif"
    
    # 输出 MP4 文件路径
    mp4_file_path = "results/fluorescence_decay2_5_channels_reconstructed_iter_30_5sigma=1to20_5_channels_111401.mp4"
    
    # 转换参数
    fps = 10  # 帧率
    resize_factor = 1.0  # 缩放因子，1.0表示不缩放
    
    # 检查输入文件是否存在
    if not os.path.exists(tif_file_path):
        print(f"错误: 找不到输入文件 {tif_file_path}")
        return
    
    try:
        # 转换文件
        convert_tif_to_mp4(tif_file_path, mp4_file_path, fps, resize_factor)
    except Exception as e:
        print(f"转换过程中出现错误: {e}")

if __name__ == "__main__":
    main()