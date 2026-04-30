"""
脚本功能：展示MC_CUP_data_Water_N10_Sigma10.mat文件的概要信息
包括文件中包含的对象及其形状等信息
"""

import scipy.io as sio
import numpy as np
import os

def show_mat_info(file_path):
    """
    展示.mat文件的信息
    参数:
        file_path: .mat文件的路径
    """
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"文件 {file_path} 不存在")
        return
    
    print(f"正在读取文件: {file_path}")
    print("=" * 50)
    
    # 加载.mat文件
    try:
        mat_data = sio.loadmat(file_path)
    except Exception as e:
        print(f"加载文件时出错: {e}")
        return
    
    # 显示文件中的所有键
    print("文件中包含的对象:")
    print("-" * 30)
    
    # 过滤掉MATLAB的元数据键（以下划线开头的）
    keys = [key for key in mat_data.keys() if not key.startswith('__')]
    
    for key in keys:
        obj = mat_data[key]
        print(f"对象名: {key}")
        
        # 显示对象类型和形状
        if isinstance(obj, np.ndarray):
            print(f"  类型: numpy.ndarray")
            print(f"  形状: {obj.shape}")
            print(f"  数据类型: {obj.dtype}")
            
            # 如果是小数组，显示部分数据
            if obj.size <= 10:
                print(f"  数据: {obj}")
            else:
                print(f"  数据范围: [{obj.min():.4f}, {obj.max():.4f}]")
                
            # 如果是2D或3D数组，显示一些统计信息
            if len(obj.shape) >= 2:
                print(f"  统计信息:")
                print(f"    最小值: {obj.min():.4f}")
                print(f"    最大值: {obj.max():.4f}")
                print(f"    平均值: {obj.mean():.4f}")
                print(f"    标准差: {obj.std():.4f}")
        else:
            print(f"  类型: {type(obj)}")
            print(f"  值: {obj}")
        
        print()
    
    # 显示文件大小
    file_size = os.path.getsize(file_path) / (1024*1024)  # 转换为MB
    print(f"文件大小: {file_size:.2f} MB")

def main():
    """
    主函数
    """
    # 指定.mat文件路径
    mat_file_path = "./data/test/MC_CUP_data_Water_N10_Sigma10.mat"
    
    # 显示文件信息
    show_mat_info(mat_file_path)

if __name__ == "__main__":
    main()