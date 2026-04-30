import numpy as np
from PIL import Image
import os

from matplotlib import pyplot as plt


def process_szu_images():
    # 定义图像路径
    image_folder = 'data/RT'
    image_files = ['RT2-640.png']
    
    # 创建256x256的全零矩阵
    A = np.zeros((640, 640), dtype=np.uint8)
    
    # 按顺序处理每个图像
    for i, img_file in enumerate(image_files):
        # 加载图像
        img_path = os.path.join(image_folder, img_file)
        img = Image.open(img_path)
        
        # 转换为灰度图（如果尚未是灰度图）
        img_gray = img.convert('L')
        
        # 转换为numpy数组并归一化到[0, 1]范围
        img_array = np.array(img_gray, dtype=np.float32) / 255.0
        
        # 二值化：大于0.5的设为1，否则为0
        binary_img = (img_array > 0.5).astype(np.uint8)
        
        # 获取实际图像尺寸
        h, w = binary_img.shape
        
        # 在矩阵A中，将对应位置标记为当前图像编号（1, 2, 3）
        # 只更新之前为0的位置（保证先出现的图像优先级更高）
        mask = (binary_img == 1) & (A[:h, :w] == 0)
        A[:h, :w][mask] = i + 1

    # 显示结果矩阵图像
    plt.imshow(A, cmap='gray')
    plt.show()

    # 保存结果矩阵
    np.save('data/RT/result_matrix_RT2.npy', A)
    np.savetxt('data/RT/result_matrix_RT2.txt', A, fmt='%d')
    
    print("处理完成！结果已保存至:")
    print("- data/RT/result_matrix_RT2.npy (二进制格式)")
    print("- data/RT/result_matrix_RT2.txt (文本格式)")
    print("\n矩阵统计信息:")
    unique, counts = np.unique(A, return_counts=True)
    for value, count in zip(unique, counts):
        print(f"值 {value}: {count} 像素")

if __name__ == "__main__":
    process_szu_images()