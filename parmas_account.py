import time
import torch
from ptflops import get_model_complexity_info

class parmas_accuout:
    def __init__(self, model, device=None):
        """
        初始化鲁棒性测试类
        :param model: 预训练的二值分割模型
        :param device: 使用的计算设备 (cuda/cpu)
        """
        self.model = model
    def run(self):
        model  = self.model
        flops, params = get_model_complexity_info(model, (3, 256, 256), as_strings=True, print_per_layer_stat=True)
        print(f"FLOPs: {flops}, Params: {params}")
        input_size = (3, 480, 640)  # 标准图像尺寸
        batch_size = 1
        calculate_images_per_minute(model, input_size, batch_size)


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