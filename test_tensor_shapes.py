import numpy as np
import scipy.io as sio
import os

# 创建测试用的MAT文件，包含不同形状的张量

# 测试1: 原始形状 (256, 256, 30)
test_data1 = np.random.rand(256, 256, 30)
sio.savemat('test_tensor1.mat', {'vgaptv': test_data1})
print(f"测试张量1形状: {test_data1.shape}")

# 测试2: 不同形状 (128, 128, 20)
test_data2 = np.random.rand(128, 128, 20)
sio.savemat('test_tensor2.mat', {'vgaptv': test_data2})
print(f"测试张量2形状: {test_data2.shape}")

# 测试3: 另一种形状 (512, 512, 10)
test_data3 = np.random.rand(512, 512, 10)
sio.savemat('test_tensor3.mat', {'vgaptv': test_data3})
print(f"测试张量3形状: {test_data3.shape}")

print("测试MAT文件已创建")