"""
MCMS-PnP算法测试主程序
基于自适应多通道融合的加权多尺度去噪方法（MCMS-PnP）在压缩超快摄影（CUP）中的实现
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

# 导入自定义模块
from model.TV_denoising import TV_denoising, TV_denoising3d
from utils.utils import clip, ssim, psnr
# from utils.ani import save_ani
from model.network_ffdnet import FFDNet
from model.network_fastdvd import FastDVDnet

from Cvxpy_Solver import Alternate_solution

# 命令行参数解析
parser = argparse.ArgumentParser(description='Select device')
parser.add_argument('--device', default=0)  # 指定GPU设备编号
# parser.add_argument('--level', default=0)
args = parser.parse_args()
device_num = args.device
# level = float(args.level)
device = 'cuda:{}'.format(device_num)  # 构造设备字符串
torch.no_grad()  # 禁用梯度计算

# 初始化FFDNet去噪模型
model = FFDNet(in_nc=1, out_nc=1, nc=64, nb=15, act_mode='R').to(device)
model.load_state_dict(torch.load('pretrained_models/ffdnet_gray.pth'))  # 加载预训练权重
model.eval()  # 设置为评估模式

# 初始化FastDVDnet去噪模型
model_FastDVD = FastDVDnet(num_input_frames=5, num_color_channels=1)
model_FastDVD = model_FastDVD.cuda()
state_temp_dict = torch.load('pretrained_models/model_gray.pth')
model_FastDVD.load_state_dict(state_temp_dict)

# from PyDRUNet.drunet_denoise import DRUNet_Denoise

# 定义损失函数
cost = torch.nn.MSELoss()


def A(x, Phi):
    """
    正向测量函数（前向传播）
    x: 输入图像 [N,C,W,H]
    Phi: 编码掩膜 [N,C,W,H]
    返回: 测量值 y
    """
    temp = x * Phi
    y = torch.sum(temp, 2, keepdim=False)
    return y


def At(dy, Phi):
    """
    反向测量函数（反向传播）
    dy: 测量值的梯度 [H, W]
    Phi: 编码掩膜 [H, W, N]
    返回: 图像域的梯度 dx [H, W, N]
    """
    # temp = torch.unsqueeze(y, 1).repeat(1,Phi.shape[1],1,1)
    temp = dy.unsqueeze(2).repeat(1, 1, Phi.shape[2])
    dx = temp * Phi
    return dx


def ffdnet_denosing(x, sigma, netvnorm_init):
    """
    使用FFDNet进行图像去噪
    x: 输入图像 [H,W,F]
    sigma: 噪声标准差
    netvnorm_init: 是否进行归一化
    返回: 去噪后的图像
    """
    image_m, image_n, image_c = x.shape
    # 冻结模型参数
    for k, v in model.named_parameters():
        v.requires_grad = False
    
    # 如果需要归一化处理
    if netvnorm_init:
        x_min = x.min().item()
        x_max = x.max().item()
        scale = 0.7
        shift = (1 - scale) / 2
        x = (x - x_min) / (x_max - x_min)
        x = x * scale + shift
        sigma = torch.tensor(sigma / (x_max - x_min) * scale, device=device)
    else:
        sigma = torch.tensor(sigma, device=device)

    frame_list = []
    # 逐帧进行去噪处理
    with torch.no_grad():
        for j in range(image_c):
            temp_x = x[:, :, j].view(1, 1, image_m, image_n)
            estimate_img = model(temp_x, sigma.view(1, 1, 1, 1))
            frame_list.append(estimate_img[0, 0, :, :])
        x = torch.stack(frame_list, dim=2)

    # 如果之前进行了归一化，现在进行反归一化
    if netvnorm_init:
        x = (x - shift) / scale
        x = x * (x_max - x_min) + x_min
    return x


def fastdvdnet_denosing(x, sigma, netvnorm_init):
    """
    使用FastDVDnet进行图像去噪
    x: 输入图像 [H,W,F]
    sigma: 噪声标准差
    netvnorm_init: 是否进行归一化
    返回: 去噪后的图像
    """
    image_m, image_n, image_c = x.shape
    # 归一化处理
    if netvnorm_init:
        x_min = x.min().item()
        x_max = x.max().item()
        scale = 0.7
        shift = (1 - scale) / 2
        x = (x - x_min) / (x_max - x_min)
        x = x * scale + shift
        sigma = torch.tensor(sigma / (x_max - x_min) * scale, device=device)
    else:
        sigma = torch.tensor(sigma, device=device)

    x = x.unsqueeze(3)  # 增加颜色维度 - [H,W,F] to [H,W,F,C=1]
    x = x.permute(2, 3, 0, 1)  # 调整维度顺序 from H x W x F x C to F x C x H x W

    windsize = 5  # 滑动窗口大小
    with torch.no_grad():
        hw = int((windsize - 1) // 2)  # 半窗口大小

        N, C, H, W = x.shape
        x_denoised = torch.empty((N, C, H, W)).cuda()
        sigma_map = sigma.expand(1, 1, H, W).cuda()

        # 对每一帧进行处理
        for frameidx in range(N):
            idx = torch.tensor(range(frameidx, frameidx + windsize)) - hw
            # % N # circular padding Changed!!!!

            idx = idx.clamp(0, N - 1)  # 边界处理
            x_seq = x[idx].reshape((1, -1, H, W))  # 重塑为 [1, W*C, H, W]

            x_denoised[frameidx] = model_FastDVD(x_seq, sigma_map)

    # 恢复原始维度顺序
    x = x_denoised.permute(2, 3, 0, 1).squeeze(3)  # back from F x C=1 x H x W to H x W x F

    # 反归一化处理
    if netvnorm_init:
        x = (x - shift) / scale
        x = x * (x_max - x_min) + x_min
    return x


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
    # image_seq = []
    # ---- 加载掩膜矩阵 ----
    mask_A = torch.from_numpy(mat_data['mask'].astype(np.float32)).to(device)  # 编码掩膜
    y = mat_data['meas'] / 1  # 测量值
    y = torch.from_numpy(y).type(torch.float32).to(device)

    # 计算掩膜平方和，用于后续归一化
    mask_sum_A = torch.sum(mask_A ** 2, dim=2, keepdim=False)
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
    x = At(torch.div(y[:, :, 1], mask_sum_A[:, :, 1]), mask_A[:, :, :, 1])  # dimension - [H,W,F]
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
    sigma = 50.  # 噪声水平参数
    i_old = 0

    # 从文件名中提取噪声等级
    try:
        min_sigma = float(re.findall(r'\d+', mat_file)[-1])  # Find the level of Noise
    except:
        min_sigma = 5

    if min_sigma < 5:
        min_sigma = 5

    # 主迭代循环（最多100次）
    for i in tqdm(range(100)):
        if i == 20: 
            netvnorm_init = False  # 第20次迭代后关闭归一化

        # 初始化列表
        ffdnet_mat_list = []
        ffdnet_list_list = []

        x_list = []
        v_list = []

        # 对每个通道进行处理
        for iC in range(nChannel):
            yy = y[:, :, iC]  # 当前通道测量值
            mask = mask_A[:, :, :, iC]  # 当前通道掩膜
            mask_sum = mask_sum_A[:, :, iC]  # 当前通道掩膜平方和
            u = u_list[iC]  # 当前通道对偶变量

            # 数据保真项更新
            yb = A(v + u, mask)  # 正向传播计算

            # 根据是否使用加速策略更新
            if acc:
                y1 = y1 + (yy - yb)
                temp = (y1 - yb) / mask_sum
            else:
                y1 = yy - yb
                temp = y1 / mask_sum
            
            # 更新x（图像变量）
            x = v + 1 * At(temp, mask)
            x_list.append(x)

            # 前10次迭代使用TV去噪
            if i < 10:
                # v = ffdnet_denosing(x+u, 50./255, netvnorm_init)
                v = TV_denoising3d(x + u, 1., 7).clamp(0, 1)  # TV去噪
                time.sleep(0.05)
                # x_list.append(x.unsqueeze(3))
                v_list.append(v)
            else:
                # 10次迭代后使用多尺度去噪
                if NoScale:
                    hypara_list = [max(sigma, min_sigma / 1)]  # 单一尺度
                else:
                    hypara_list = [20., 10., 5., 3., 1.]  # 多尺度参数列表

                ffdnet_num = len(hypara_list)
                tv_num = ffdnet_num

                # 根据选择的去噪器进行多尺度去噪
                if denoiser == 'ffdnet':
                    ffdnet_list = [ffdnet_denosing(x + u, level / 255., netvnorm_init).clamp(0, 1) for level in
                                   hypara_list]
                if denoiser == 'fastdvd':
                    ffdnet_list = [fastdvdnet_denosing(x + u, level / 255., netvnorm_init).clamp(0, 1) for level in
                                   hypara_list]
                # if denoiser == 'drunet':
                #     ffdnet_list = [DRUNet_Denoise(x + u, level / 255., netvnorm_init).clamp(0, 1) for level in
                #                    hypara_list]

                ffdnet_list_list.append(ffdnet_list)

                # 将去噪结果转换为矩阵形式
                ffdnet_mat = np.stack(
                    [x_ele.transpose(1, 0).cpu().numpy().reshape(-1).astype(np.float64) for x_ele in ffdnet_list],
                    axis=0)
                ffdnet_mat_list.append(ffdnet_mat)

        # 前10次迭代直接更新v
        if i < 10:
            v_add = 0
            for idx in range(nChannel):
                v_add += v_list[idx]
            v = v_add / nChannel
            continue

        # 单通道处理
        if NoMuilt:
            ffdnet_list = ffdnet_list_list[0]  # Channel 1

            v_add = 0
            for idx in range(ffdnet_num):
                v_add += ffdnet_list[idx]
            v = v_add / ffdnet_num

        else:
            # 多通道处理
            ffdnet_list = ffdnet_list_list[0]  # Channel 1
            tv_list = ffdnet_list_list[1]  # Channel 2
            ffdnet_mat = ffdnet_mat_list[0].T
            tv_mat = ffdnet_mat_list[1].T

            # 无权重或无尺度处理
            if NoWeight or NoScale:
                v_add = 0
                for ndx in range(nChannel):
                    tv_list = ffdnet_list_list[ndx]
                    for idx in range(ffdnet_num):
                        v_add += tv_list[idx]
                v = v_add / ffdnet_num / nChannel
            else:
                # 使用凸优化求解器计算最优权重
                w_1, w_2 = Alternate_solution(ffdnet_mat[image_n // 2:-1:image_m, :],
                                              tv_mat[image_n // 2:-1:image_m, :], iter=3)
                w_list.append(np.round(w_1, 4))
                w_list2.append(np.round(w_2, 4))

                # 加权融合
                v_ffdnet, v_tv = 0, 0
                for idx in range(ffdnet_num):
                    v_ffdnet += w_1[idx] * ffdnet_list[idx]
                for idx in range(tv_num):
                    v_tv += w_2[idx] * tv_list[idx]
                v = 0.5 * (v_ffdnet + v_tv)  # 平均融合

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
folder = './data/test/'
file_list = getExtfileList(folder, 'mat')  # 获取所有.mat文件

file_list = [file_list[0]]  # 只处理第一个文件
# In[ ]: Main
# 算法配置参数
NoMuilt = False  # True# 是否使用多通道
NoScale = False  # True# 是否使用多尺度
NoWeight = False  # True# 是否使用权重融合

denoiser = 'ffdnet'  # {ffdnet, drunet, fastdvd} 选择去噪器

w_list = []  # 权重列表
w_list2 = []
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