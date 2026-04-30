import numpy as np
import scipy.io as sio
import tifffile
import matplotlib.pyplot as plt


def convert_tif_to_mat(tif_file_path, mat_file_path, n_channel=2):
    """
    将 TIFF 图像序列文件转换为 MAT 文件

    参数:
    tif_file_path: TIFF 文件路径
    mat_file_path: 输出的 MAT 文件路径
    """
    # 读取 TIFF 图像序列
    image_sequence = tifffile.imread(tif_file_path)
    h = image_sequence.shape[1]
    w = image_sequence.shape[2]
    n = image_sequence.shape[0]

    # 检查图像维度并适当调整
    if image_sequence.ndim == 3:
        # 如果是 (frames, height, width) 格式，转换为 (height, width, frames)
        image_sequence = np.transpose(image_sequence, (1, 2, 0))
    elif image_sequence.ndim != 3:
        raise ValueError("不支持的图像维度，请检查 TIFF 文件格式")

    # 对图像序列进行归一化，确保像素值在0到1之间
    image_max = np.max(image_sequence)
    if image_max > 1.0:
        print(f"检测到图像未归一化，最大像素值为 {image_max}，正在进行归一化处理...")
        image_sequence_normalized = (image_sequence / image_max).astype(np.float16)
        print(
            f"归一化完成，新的像素值范围为 [{np.min(image_sequence_normalized):.6f}, {np.max(image_sequence_normalized):.6f}]")
    else:
        print("图像已归一化，无需处理")
        image_sequence_normalized = image_sequence.astype(np.float16)

    # 生成mask
    mask1 = np.random.randint(0, 2, size=(h, w))
    # mask2 = np.zeros_like(mask1)
    # for i in range(h):
    #     for j in range(w):
    #         mask2[i, j] = 1 if mask1[i, j] == 0 else 0

    # if n_channel == 1:
    #     mask = mask1.astype(np.float64)
    # else:
    #     mask = np.stack((mask1, mask2), axis=2)
    #

    if n_channel == 1:
        mask = mask1.astype(bool)  # 使用布尔类型节省空间
        meas = np.zeros((h + n - 1, w), dtype=np.float16)
        for i in range(n):
            meas[i:i + h, :] += image_sequence_normalized[:, :, i] * mask

    else:
        # 初始化mask时就考虑维度
        mask = mask1.astype(bool)  # 使用布尔类型节省空间
        for _ in range(n_channel - 1):  # 注意这里减1，因为我们已经有了第一个mask
            mask_i = np.random.randint(0, 2, size=(h, w)).astype(bool)
            # 使用np.stack在最后一个轴(-1)上堆叠
            mask = np.stack([mask, mask_i], axis=-1) if mask.ndim == 2 else np.concatenate([mask, mask_i[..., np.newaxis]], axis=-1)

        # 对于meas，同样使用stack方法
        meas_list = []
        for i in range(n_channel):
            meas_i = np.zeros((h + n - 1, w), dtype=np.float16)
            for j in range(n):
                meas_i[j:j + h, :] += image_sequence_normalized[:, :, j] * mask[:, :, i]
            meas_list.append(meas_i)

        # 最后堆叠所有的meas
        meas = np.stack(meas_list, axis=-1)



    # 生成meas，使用归一化前的图像序列来保持原始强度值
    # meas1 = np.zeros((h + n - 1, w))
    # meas2 = np.zeros((h + n - 1, w))
    # for i in range(n):
    #     meas1[i:i + h, :] += image_sequence_normalized[:, :, i] * mask1
    #     meas2[i:i + h, :] += image_sequence_normalized[:, :, i] * mask2
    # if n_channel == 1:
    #     meas = meas1
    # else:
    #     meas = np.stack((meas1, meas2), axis=2)

    # 创建要保存到 MAT 文件的数据字典
    # 保存归一化后的图像序列作为 orig
    mat_data = {'orig': image_sequence_normalized, 'mask': mask, 'meas': meas}

    # 保存为 MAT 文件
    sio.savemat(mat_file_path, mat_data)

    # print(f"成功将 {tif_file_path} 转换为 {mat_file_path}")
    # print(f"图像序列形状: {image_sequence_normalized.shape}")
    # print(f"Orig 像素值范围: [{np.min(image_sequence_normalized):.6f}, {np.max(image_sequence_normalized):.6f}]")
    # print(f"Meas 像素值范围: [{np.min(meas):.6f}, {np.max(meas):.6f}]")

    # 显示 meas 图像

    #
    # plt.subplot(1, 2, 1)
    # plt.imshow(meas1, cmap='gray')
    # plt.title('Meas Channel 1')
    # plt.colorbar()
    # for i in range(n_channel):
    #     plt.figure(figsize=(5, 5))
    #     # plt.subplot(1, 2, i + 1)
    #     plt.imshow(meas[:, :, i], cmap='gray')
    #     plt.title(f'Meas Channel {i + 1}')
    #     plt.colorbar()
    #     plt.tight_layout()
    #     plt.show()

    return meas


def main():
    iter = 3000
    for i in range(iter):
        # 输入 TIFF 文件路径
        tif_file_path = 'data/szu-3000/fluorescence_sequence_' + str(i + 1) + '.tif'

        # 输出 MAT 文件路径
        mat_file_path = 'data/szu-3000/mat/fluorescence_sequence_' + str(i + 1) + '.mat'

        # 转换文件
        meas = convert_tif_to_mat(tif_file_path, mat_file_path, n_channel=2)
        print(f"MAT数据已生成并保存至: {mat_file_path}")

    # 验证转换结果
    # print("\n验证转换结果:")
    # mat_data = sio.loadmat(mat_file_path)
    # print(f"MAT 文件中的变量: {[key for key in mat_data.keys() if not key.startswith('__')]}")
    # print(f"orig 变量的形状: {mat_data['orig'].shape}")
    # print(f"mask 变量的形状: {mat_data['mask'].shape}")
    # print(f"meas 变量的形状: {mat_data['meas'].shape}")
    # print(f"Orig 像素值范围: [{np.min(mat_data['orig']):.6f}, {np.max(mat_data['orig']):.6f}]")
    # print(f"Meas 像素值范围: [{np.min(mat_data['meas']):.6f}, {np.max(mat_data['meas']):.6f}]")


if __name__ == "__main__":
    main()