"""
MCMS-PnP算法测试主程序
基于自适应多通道融合的加权多尺度去噪方法（MCMS-PnP）在压缩超快摄影（CUP）中的实现
【参考相机空间限制版本】
"""
import torch
import os, re
import gc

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
import matplotlib.pyplot as plt
import matplotlib.pyplot as plot
from skimage import io  # 添加这一行以支持保存 TIFF 图像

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


def A_(x, Phi):
    """
    正向测量函数（前向传播）
    x: 输入图像 [H, W, N]
    Phi: 编码掩膜 [H, W]
    返回: 测量值 y: [H + N - 1, W]
    """
    temp = torch.zeros(x.shape[0] + x.shape[2] - 1, x.shape[1]).to(device)
    for i in range(x.shape[2]):
        temp[i:i + x.shape[0], :] += x[:, :, i] * Phi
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
        dx[:, :, i] = dy[i:Phi.shape[0] + i, :]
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


def weight_mask(orig, mask):
    weight = torch.sum(orig, dim=2, keepdim=False)
    new_mask = torch.zeros(mask.shape).to(device)
    new_mask[weight > 0] = 1
    return new_mask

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
    # 现在的掩膜矩阵mask_A都是 256 * 256 * 2 的了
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
    # for i in range(mask_A.shape[2]):  # 加权重
    #     mask_A[:, :, i] = weight_mask(im_orig, mask_A[:, :, i])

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

    weight = torch.sum(im_orig, dim=2, keepdim=False)
    ww = weight.cpu().numpy()
    # 广播权重，weight_v [H, W, N]
    weight_v = weight.view(image_m, image_n, 1).expand(image_m, image_n, image_c)
    # weight_v中大于0的元素全部设为1
    weight_v[weight_v > 1] = 1
    # 将weight_v保存为tiff格式图像
    # io.imsave(output_dir + '/' + output_base_name + '_reference_CCD.tif', weight_v)
    # 显示weight_v的第一帧图像
    # plt.imshow(weight_v[:, :, 0].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
    # plt.show()
    # 将weight以其最大值作为分母，进行归一化，并转换为uint8
    # weight = weight.cpu().numpy()
    weight = ww / ww.max()
    weight = weight * 255
    weight = weight.astype(np.uint8)
    # plt.imshow(weight, cmap='gray', vmin=0, vmax=255)
    # plt.show()

    # 主迭代循环（最多100次）
    for i in tqdm(range(50)):
        if i == 20:
            netvnorm_init = False  # 第20次迭代后关闭归一化

        # # 每5次迭代显示一次张量v的第5、第10、第15帧图像，作为子图一起显示
        # if i % 5 == 0 and image_c > 20:
        #     fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        #
        #     # 显示第5帧
        #     im0 = axes[0, 0].imshow(v[:, :, 5].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
        #     axes[0, 0].set_title(f'Iteration {i}, Frame 5')
        #     axes[0, 0].axis('off')
        #     plt.colorbar(im0, ax=axes[0, 0])
        #
        #     # 显示第10帧
        #     im1 = axes[0, 1].imshow(v[:, :, 10].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
        #     axes[0, 1].set_title(f'Iteration {i}, Frame 10')
        #     axes[0, 1].axis('off')
        #     plt.colorbar(im1, ax=axes[0, 1])
        #
        #     # 显示第15帧
        #     im2 = axes[1, 0].imshow(v[:, :, 15].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
        #     axes[1, 0].set_title(f'Iteration {i}, Frame 15')
        #     axes[1, 0].axis('off')
        #     plt.colorbar(im2, ax=axes[1, 0])
        #
        #     # 显示第20帧
        #     im3 = axes[1, 1].imshow(v[:, :, 20].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
        #     axes[1, 1].set_title(f'Iteration {i}, Frame 20')
        #     axes[1, 1].axis('off')
        #     plt.colorbar(im3, ax=axes[1, 1])
        #
        #     plt.tight_layout()
        #     plt.show()

        # 初始化列表
        ffdnet_mat_list = []
        ffdnet_list_list = []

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

            # 前10次迭代使用TV去噪
            if i < 10:
                # v = ffdnet_denosing(x+u, 50./255, netvnorm_init)
                v = TV_denoising(x + u, 1., 7).clamp(0, 1)  # TV去噪
                time.sleep(0.05)
                # x_list.append(x.unsqueeze(3))
                v_list.append(v)
            else:
                # 10次迭代后使用多尺度去噪
                if NoScale:
                    hypara_list = [max(sigma, min_sigma / 1)]  # 单一尺度
                else:
                    hypara_list = [20., 10., 5., 2., 1.]  # 多尺度参数列表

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
                # if denoiser == 'tv':
                #     ffdnet_list = [TV_denoising(x + u, level / 1., 5).clamp(0, 1) for level in hypara_list]

                if denoiser == 'tv':
                    ffdnet_list = [TV_denoising(x + u, 1., 5).clamp(0, 1) for level in hypara_list]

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

        # for iv in range(v.shape[2]):
        #     v[:, :, iv][weight > 0] = v[:, :, iv]
        v = v * weight_v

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

        # 每5次迭代显示一次张量v的第5、第10、第15帧图像，作为子图一起显示
        # if i % 3 == 0 and image_c > 20:
        #     fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        #
        #     # 显示第5帧
        #     im0 = axes[0].imshow(v[:, :, 5].cpu().numpy(), cmap='gray')
        #     axes[0].set_title(f'Iteration {i}, Frame 5')
        #     axes[0].axis('off')
        #     plt.colorbar(im0, ax=axes[0])
        #
        #     # 显示第10帧
        #     im1 = axes[1].imshow(v[:, :, 10].cpu().numpy(), cmap='gray')
        #     axes[1].set_title(f'Iteration {i}, Frame 10')
        #     axes[1].axis('off')
        #     plt.colorbar(im1, ax=axes[1])
        #
        #     # 显示第15帧
        #     im2 = axes[2].imshow(v[:, :, 15].cpu().numpy(), cmap='gray')
        #     axes[2].set_title(f'Iteration {i}, Frame 15')
        #     axes[2].axis('off')
        #     plt.colorbar(im2, ax=axes[2])
        #
        #     # 显示第20帧
        #     im3 = axes[3].imshow(v[:, :, 20].cpu().numpy(), cmap='gray')
        #     axes[3].set_title(f'Iteration {i}, Frame 20')
        #     axes[3].axis('off')
        #     plt.colorbar(im3, ax=axes[3])
        #
        #     plt.tight_layout()
        #     plt.show()

    # 限制像素值范围
    v.clamp_(0, 1)
    im_orig.clamp_(0, 1)

    # 计算评估指标
    psnr_ = psnr(v, im_orig)
    # psnr_ = [psnr(x[..., kv], im_orig[..., kv]) for kv in range(image_c)]
    ssim_ = [ssim(v[..., kv], im_orig[..., kv]) for kv in range(image_c)]

    return np.mean(psnr_), np.mean(ssim_), v.cpu().numpy(), im_orig.data.cpu().numpy(), weight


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
folder = './data/szu-3000/mat/'
file_list = getExtfileList(folder, 'mat')  # 获取所有.mat文件

# file_list = [file_list[0]]  # 只处理第一个文件
# file_list = file_list[1810:]
# In[ ]: Main
# 算法配置参数
NoMuilt = False  # True # 是否使用多通道
NoScale = False  # True # 是否使用多尺度
NoWeight = False  # True # 是否使用权重融合

denoiser = 'ffdnet'  # {ffdnet, drunet, fastdvd, tv} 选择去噪器

w_list = []  # 权重列表
w_list2 = []
results = []  # 结果列表

# 处理文件列表
file_count = len(file_list)
for index, mat_file in enumerate(file_list):
    print('正在读取第%s/%s个文件:%s' % (index + 1, file_count, mat_file))
    begin_time = time.time()

    psnr_res, ssim_res, output, orig, reference_ccd = run(mat_file)  # Main Funtion 执行主函数
    result = [mat_file, psnr_res, ssim_res, output, orig]
    results.append(result)

    end_time = time.time()
    running_time = end_time - begin_time
    print('Result PSNR {:.2f}, SSIM {:.4f}, Running Time {:.2f}'.format(psnr_res, ssim_res, running_time))

    # 显示结果
    # for kk in range(output.shape[2]):
    #     ShowData = np.concatenate((orig, output), axis=0)
    #     plot.imshow(ShowData[:, :, kk])
    #     plot.show()

    # 保存重建结果为 TIFF 图像序列
    # 确保输出目录存在
    # output_dir = os.path.dirname(mat_file) if os.path.dirname(mat_file) else '.'
    output_dir = 'results/szu-3000'
    output_base_name = os.path.splitext(os.path.basename(mat_file))[0]

    # 保存原始图像序列（需要调整维度顺序）
    # orig_tiff_path = os.path.join(output_dir, output_base_name + '_orig.tif')
    # # 调整维度顺序从 [H, W, F] 转换为 [F, H, W] 以正确保存为图像序列
    # orig_transposed = np.transpose(orig, (2, 0, 1))
    # # 转换数据类型并保存原始图像序列
    # orig_uint8 = (orig_transposed * 255).astype(np.uint8)
    # io.imsave(orig_tiff_path, orig_uint8)
    # print(f'原始图像序列已保存到: {orig_tiff_path}')

    # 保存重建图像序列（需要调整维度顺序）
    output_tiff_path = os.path.join(output_dir,
                                    output_base_name + '_reconstructed_50iters.tif')
    # 调整维度顺序从 [H, W, F] 转换为 [F, H, W] 以正确保存为图像序列
    output_transposed = np.transpose(output, (2, 0, 1))
    # 转换数据类型并保存重建图像序列
    output_uint8 = (output_transposed * 255).astype(np.uint8)
    io.imsave(output_tiff_path, output_uint8)
    io.imsave(output_dir + '/CCD/' + output_base_name + '_reference_CCD.tif', reference_ccd)
    print(f'重建图像序列已保存到: {output_tiff_path}')

    # 清理当前文件处理结果以释放内存
    del output, orig, reference_ccd
    torch.cuda.empty_cache()  # 清空GPU缓存

    gc.collect()  # 强制垃圾回收
    # 如果results列表变得太大，可以选择性地清理或只保留最近的结果
    if len(results) > 100:  # 保留最近100个结果
        results = results[-50:]  # 只保留最近50个结果

# 最终清理
del file_list, results, w_list, w_list2
torch.cuda.empty_cache()
gc.collect()

print("所有文件处理完成")
