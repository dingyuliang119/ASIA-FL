from ptflops import get_model_complexity_info
import torch
import torchvision.models as models

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.utils import findLastCheckpoint, save_image, adjust_learning_rate

# from models.seg_hrnet import get_seg_model
# from models.seg_hrnet_config import get_hrnet_cfg
# from models.NLCDetection import NLCDetection
# from models.detection_head import DetectionHead
from utils.config import get_pscc_args
from utils.load_tdata import TrainData
from utils.load_tdata import ValData
import torchvision
from torchinfo import summary
from ptflops import get_model_complexity_info
from parmas_account import parmas_accuout
from network.ours_ding import NestedUNet

device = torch.device('cuda:0')
device_ids = [0]
# 创建一个模型实例，这里以 ResNet-50 为例

# load train data
FENet_name = 'Convnext'
FENet = NestedUNet()
FENet = FENet.to(device)

# model = torchvision.models.resnet50()
# summary(model, input_size=(1, 3, 256, 256))

import time
import torch


def calculate_images_per_minute(model, input_size, batch_size, warmup=10, test_runs=100):
    """
    计算GPU每分钟能处理的图像数量

    参数:
        model: 要测试的模型
        input_size: 输入图像尺寸 (C, H, W)
        batch_size: 批处理大小
        warmup: 预热迭代次数
        test_runs: 正式测试迭代次数
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # 创建随机输入数据
    dummy_input = torch.randn(batch_size, *input_size, device=device)

    # 预热
    print(f"预热 {warmup} 次迭代...")
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    # 正式测试
    print(f"开始正式测试 {test_runs} 次迭代...")
    start_time = time.time()
    with torch.no_grad():
        for _ in range(test_runs):
            _ = model(dummy_input)
    end_time = time.time()

    # 计算指标
    total_images = batch_size * test_runs
    total_time = end_time - start_time
    images_per_second = total_images / total_time
    images_per_minute = images_per_second * 60

    # 打印GPU信息
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"\nGPU: {gpu_name}")

    print(f"\n测试结果:")
    print(f"- 总处理图像数: {total_images}")
    print(f"- 总耗时: {total_time:.4f} 秒")
    print(f"- 每秒处理图像数: {images_per_second:.2f} images/s")
    print(f"- 每分钟处理图像数: {images_per_minute:.2f} images/min")


# 测试用例
if __name__ == "__main__":


    model = FENet
    model.eval()
    parmas_accuout = parmas_accuout(model)
    parmas_accuout.run()

    exit()
    # model = torchvision.models.resnet50()
    flops, params = get_model_complexity_info(model, (3, 256, 256), as_strings=True, print_per_layer_stat=True)
    print(f"FLOPs: {flops}, Params: {params}")
    input_size = (3, 480, 640)  # 标准图像尺寸
    batch_size = 1

    calculate_images_per_minute(model, input_size, batch_size)


