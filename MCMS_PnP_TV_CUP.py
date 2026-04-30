"""
MCMS-PnP-TV算法测试主程序
基于自适应多通道融合的加权多尺度去噪方法（MCMS-PnP-TV）在压缩超快摄影（CUP）中的实现
只使用TV3D降噪器进行图像重建
"""
import torch
import os, re

# 解决多线程问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch.optim as optim
import torch.nn as nn
import numpy as np
import scipy.io as sio
import argparse
from tqdm import tqdm
import cvxpy as cp
import time
import matplotlib.pyplot as plot
from skimage import io  # 添加这一行以支持保存 TIFF 图像

# 导入自定义模块
from model.TV_denoising import TV_denoising, TV_denoising3d
from utils.utils import clip, ssim, psnr
from Cvxpy_Solver import Alternate_solution

# 命令行参数解析
parser = argparse.ArgumentParser(description='Select device')
parser.add_argument('--device', default=0)  # 指定GPU设备编号
args = parser.parse_args()
device_num = args.device
device = 'cuda:{}'.format(device_num)  # 构造设备字符串
torch.no_grad()  # 禁用梯度计算

# 定义损失函数
cost = torch.nn.MSELoss()


def A_(x, Phi):
    """
    正向测量函数（前向传播）
    x: 输入图像 [H, W, N]
    Phi: 编码掩膜 [H, W]
    返回: 测量值 y: [H + N - 1, W]
    """
    temp = torch.zeros(x.shape[0] + x.shape[2] - 1, x.shape[1]).to(device)
    for i in range(x.shape[2]):
        temp[i:i+x.shape[0], :] += x[:, :, i] * Phi
    return temp


def A(x, Phi):
    """
    正向测量函数（前向传播）
    x: 输入图像 [H, W, N]
    Phi: 编码掩膜 [H, W, N]
    返回: 测量值 y [H, W]
    """
    temp = x * Phi
    y = torch.sum(temp, 2, keepdim=False)
    return y


def At_(dy, Phi, n):
    """
    反向测量函数（反向传播）
    dy: 测量值的梯度 [H + N - 1, W]
    Phi: 编码掩膜 [H, W, N] -> [H, W]
    返回: 图像域的梯度 dx [H, W, N]
    """
    dx = torch.zeros(Phi.shape[0], Phi.shape[1], n).to(device)
    for i in range(n):
        dx[:, :, i] = dy[i:Phi.shape[0]+i, :]
    Phi = Phi.unsqueeze(2).repeat(1, 1, n).to(device)
    dx = dx * Phi
    return dx


def At(dy, Phi):
    """
    反向测量函数（反向传播）
    dy: 测量值的梯度 [H, W]
    Phi: 编码掩膜 [H, W, N]
    返回: 图像域的梯度 dx [H, W, N]
    """
    temp = dy.unsqueeze(2).repeat(1, 1, Phi.shape[2])
    dx = temp * Phi
    return dx


def run(mat_file):
    """
    主运行函数，执行压缩图像重建
    mat_file: 包含测量数据和掩膜的.mat文件路径
    返回: PSNR, SSIM, 重建图像, 原始图像
    """
    # 加载.mat文件数据
    mat_data = sio.loadmat(mat_file)
    im_orig = mat_data['orig'] / 1  # 原始图像
    im_orig = torch.from_numpy(im_orig).type(torch.float32).to(device)
    image_m, image_n, image_c = im_orig.shape
    # ---- 加载掩膜矩阵 ----
    # 现在的掩模矩阵mask_A都是 256 * 256 * 2 的了
    mask_A = torch.from_numpy(mat_data['mask'].astype(np.float32)).to(device)  # 编码掩膜
    y = mat_data['meas'] / 1  # 测量值
    y = torch.from_numpy(y).type(torch.float32).to(device)

    # 计算掩膜平方和，用于后续归一化
    # mask_sum_A: (256 + image_c - 1) * 256 * 2
    mask_sum_A = torch.zeros(image_m + image_c - 1, image_n, mask_A.shape[2]).to(device)
    for i in range(mask_A.shape[2]):
        for j in range(image_c):
            mask_sum_A[j:image_m + j, :, i] += mask_A[:, :, i]
    # mask_sum_A = torch.sum(mask_A ** 2, dim=2, keepdim=False)
    mask_sum_A[mask_sum_A == 0] = 1  # 防止除零错误

    # 获取通道数
    try:
        nChannel = y.size(2)
    except:
        nChannel = 1

    netvnorm_init = False  # 是否进行归一化初始化
    acc = False  # 是否使用加速策略

    # 多通道处理选项
    if NoMuilt:  # Channel
        nChannel = 1  # Single

    # 初始化变量
    x = At_(torch.div(y[:, :, 1], mask_sum_A[:, :, 1]), mask_A[:, :, 1], image_c)  # mask_A改了维度, x: [H, W, N]
    v = x  # 重建图像初始化
    u = torch.zeros_like(x, dtype=torch.float32, device=device)  # 对偶变量初始化

    # 为每个通道创建对偶变量列表
    u_list = []
    for iC in range(nChannel):
        u_list.append(u)

    y1 = torch.zeros_like(y, dtype=torch.float32, device=device)  # 临时变量

    # 初始化优化参数
    v_old = v
    delta_v_old = 1
    sigma = 5.  # 噪声水平参数
    i_old = 0

    # 从文件名中提取噪声等级
    try:
        min_sigma = float(re.findall(r'\d+', mat_file)[-1])  # Find the level of Noise
    except:
        min_sigma = 1

    if min_sigma < 1:
        min_sigma = 1

    # 主迭代循环（最多100次）
    for i in tqdm(range(100)):
        if i == 20:
            netvnorm_init = False  # 第20次迭代后关闭归一化

        # 初始化列表
        tv_mat_list = []
        tv_list_list = []

        x_list = []
        v_list = []

        # 对每个通道进行处理
        for iC in range(nChannel):
            yy = y[:, :, iC]  # 当前通道测量值
            mask = mask_A[:, :, iC]  # 当前通道掩膜 256*256
            mask_sum = mask_sum_A[:, :, iC]  # 当前通道掩膜平方和
            u = u_list[iC]  # 当前通道对偶变量

            # 数据保真项更新
            yb = A_(v + u, mask)  # 正向传播计算

            # 根据是否使用加速策略更新
            if acc:
                y1 = y1 + (yy - yb)
                temp = (y1 - yb) / mask_sum
            else:
                y1 = yy - yb
                temp = y1 / mask_sum

            # 更新x（图像变量）
            x = v + 1 * At_(temp, mask, image_c)
            x_list.append(x)

            # 在所有迭代中使用TV去噪
            if NoScale:
                hypara_list = [max(sigma, min_sigma / 1)]  # 单一尺度
            else:
                hypara_list = [5., 2., 1.]  # 多尺度参数列表

            tv_num = len(hypara_list)
            
            # 使用TV3D降噪器进行多尺度去噪
            tv_list = [TV_denoising3d(x + u, level, 7).clamp(0, 1) for level in hypara_list]
            tv_list_list.append(tv_list)

            # 将去噪结果转换为矩阵形式
            tv_mat = np.stack(
                [x_ele.transpose(1, 0).cpu().numpy().reshape(-1).astype(np.float64) for x_ele in tv_list],
                axis=0)
            tv_mat_list.append(tv_mat)

        # 单通道处理
        if NoMuilt:
            tv_list = tv_list_list[0]  # Channel 1

            v_add = 0
            for idx in range(tv_num):
                v_add += tv_list[idx]
            v = v_add / tv_num

        else:
            # 多通道处理
            # 只使用TV去噪结果
            tv_list = tv_list_list[0]  # Channel 1
            tv_mat = tv_mat_list[0].T

            # 无权重或无尺度处理
            if NoWeight or NoScale:
                v_add = 0
                for ndx in range(nChannel):
                    tv_list = tv_list_list[ndx]
                    for idx in range(tv_num):
                        v_add += tv_list[idx]
                v = v_add / tv_num / nChannel
            else:
                # 使用凸优化求解器计算最优权重
                # 只使用一个通道的数据进行权重计算
                w_1 = np.ones(tv_num) / tv_num  # 简化权重计算
                w_list.append(np.round(w_1, 4))

                # 加权融合
                v_tv = 0
                for idx in range(tv_num):
                    v_tv += w_1[idx] * tv_list[idx]
                v = v_tv  # 直接使用TV去噪结果

        # 检查收敛性
        delta_v = cost(v, v_old)
        v_old = v

        # 动态调整噪声参数
        if NoScale and delta_v > delta_v_old * 0.9 or i - i_old > 10:
            sigma = sigma * 0.95
            i_old = i

        # 收敛判断
        if delta_v < 2e-8:
            break  # Range
        delta_v_old = delta_v

        # 更新对偶变量
        for iC in range(nChannel):
            # u_list[iC] = u_list[iC] - v + x_list[iC]
            u_list[iC] = 0

    # 限制像素值范围
    v.clamp_(0, 1)
    im_orig.clamp_(0, 1)

    # 计算评估指标
    psnr_ = psnr(v, im_orig)
    # psnr_ = [psnr(x[..., kv], im_orig[..., kv]) for kv in range(image_c)]
    ssim_ = [ssim(v[..., kv], im_orig[..., kv]) for kv in range(image_c)]

    return np.mean(psnr_), np.mean(ssim_), v.cpu().numpy(), im_orig.data.cpu().numpy()


def getExtfileList(filepath, extensionName):
    """
    获取指定路径下特定扩展名的文件列表
    filepath: 文件夹路径
    extensionName: 扩展名（如'mat'）
    返回: 文件路径列表
    """
    filelists = []
    for eachfilePath, d, filelist in os.walk(filepath):
        for eachfilename in filelist:
            if eachfilename.split(".")[-1].lower() == extensionName.lower():
                tempfile = os.path.join(eachfilePath, eachfilename)
                filelists.append(tempfile)
    return filelists


# In[ ]:
# 设置测试数据文件夹
folder = './data/test/CUP/'
file_list = getExtfileList(folder, 'mat')  # 获取所有.mat文件

file_list = [file_list[0]]  # 只处理第一个文件
# In[ ]: Main
# 算法配置参数
NoMuilt = False  # True # 是否使用多通道
NoScale = False  # True # 是否使用多尺度
NoWeight = False  # True # 是否使用权重融合

w_list = []  # 权重列表
results = []  # 结果列表

# 处理文件列表
file_count = len(file_list)
for index, mat_file in enumerate(file_list):
    print('正在读取第%s/%s个文件:%s' % (index + 1, file_count, mat_file))
    begin_time = time.time()

    psnr_res, ssim_res, output, orig = run(mat_file)  # Main Funtion 执行主函数
    result = [mat_file, psnr_res, ssim_res, output, orig]
    results.append(result)

    end_time = time.time()
    running_time = end_time - begin_time
    print('Result PSNR {:.2f}, SSIM {:.4f}, Running Time {:.2f}'.format(psnr_res, ssim_res, running_time))

    # 显示结果
    for kk in range(output.shape[2]):
        ShowData = np.concatenate((orig, output), axis=0)
        plot.imshow(ShowData[:, :, kk])
        plot.show()
    
    # 保存重建结果为 TIFF 图像序列
    # 确保输出目录存在
    # output_dir = os.path.dirname(mat_file) if os.path.dirname(mat_file) else '.'
    output_dir = 'results'
    output_base_name = os.path.splitext(os.path.basename(mat_file))[0]
    
    # 保存原始图像序列（需要调整维度顺序）
    orig_tiff_path = os.path.join(output_dir, output_base_name + '_orig.tif')
    # 调整维度顺序从 [H, W, F] 转换为 [F, H, W] 以正确保存为图像序列
    orig_transposed = np.transpose(orig, (2, 0, 1))
    # 转换数据类型并保存原始图像序列
    orig_uint16 = (orig_transposed * 65535).astype(np.uint16)
    io.imsave(orig_tiff_path, orig_uint16)
    print(f'原始图像序列已保存到: {orig_tiff_path}')
    
    # 保存重建图像序列（需要调整维度顺序）
    output_tiff_path = os.path.join(output_dir, output_base_name + '_reconstructed_TV_CUP.tif')
    # 调整维度顺序从 [H, W, F] 转换为 [F, H, W] 以正确保存为图像序列
    output_transposed = np.transpose(output, (2, 0, 1))
    # 转换数据类型并保存重建图像序列
    output_uint16 = (output_transposed * 65535).astype(np.uint16)
    io.imsave(output_tiff_path, output_uint16)
    print(f'重建图像序列已保存到: {output_tiff_path}')
