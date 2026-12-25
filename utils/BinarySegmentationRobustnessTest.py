import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io
import matplotlib.pyplot as plt


class BinarySegmentationRobustnessTest:
    def __init__(self, model, device=None):
        """
        初始化鲁棒性测试类
        :param model: 预训练的二值分割模型
        :param device: 使用的计算设备 (cuda/cpu)
        """
        self.model = model
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.criterion = nn.BCEWithLogitsLoss()

    def jpeg_compress(self, image, quality):
        """
        应用JPEG压缩
        :param image: 输入图像 (H,W,C) numpy数组 [0,1]
        :param quality: JPEG压缩质量 (0-100)
        :return: 压缩后的图像
        """
        # 如果是tensor，先转换为numpy数组
        if torch.is_tensor(image):
            image = image.detach().cpu().numpy()
            if image.ndim == 4:  # 如果有batch维度
                image = image[0]
            image = image.transpose(1, 2, 0)  # (C,H,W) -> (H,W,C)
        img = Image.fromarray((image * 255).astype(np.uint8))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        compressed_img = Image.open(buf)
        return np.array(compressed_img) / 255.0

    def fgsm_attack(self, image, mask, epsilon):
        """
        生成FGSM对抗样本
        :param image: 输入图像 tensor (1,C,H,W)
        :param mask: 真实分割mask tensor (1,1,H,W)
        :param epsilon: 扰动强度
        :return: 对抗样本 tensor
        """
        mask = mask.squeeze()
        # 确保输入张量需要梯度
        if not image.requires_grad:
            image = image.clone().detach().requires_grad_(True)

        # 确保模型处于训练模式
        was_training = self.model.training
        self.model.train()

        try:
            # 前向传播
            outputs = self.model(image)
            pred_mask = outputs[0].squeeze()
            # 计算损失
            loss = self.criterion(pred_mask, mask)

            # 反向传播计算梯度
            self.model.zero_grad()
            loss.backward()
            # print("dfd")
            # 检查梯度是否存在
            if image.grad is None:
                raise RuntimeError("梯度计算失败，可能原因：\n"
                                   "1. 模型中有不参与梯度计算的层（如某些自定义层）\n"
                                   "2. 输入张量的requires_grad未正确设置\n"
                                   "3. 计算图被中断（如使用了.detach()或torch.no_grad()）")

            # 生成对抗样本
            with torch.no_grad():
                perturbed_image = image + epsilon * image.grad.sign()
                perturbed_image = torch.clamp(perturbed_image, 0, 1)

            return perturbed_image.detach()

        finally:
            # 恢复模型原始训练状态
            self.model.train(was_training)

    def evaluate_model(self, image_tensor, mask_tensor):
        """
        评估模型在给定输入上的性能
        :param image_tensor: 输入图像 tensor (1,C,H,W)
        :param mask_tensor: 真实mask tensor (1,1,H,W)
        :return: dice系数, iou分数
        """
        with torch.no_grad():
            outputs = self.model(image_tensor)
            pred_mask = outputs[0]
            binary_mask1 = torch.zeros_like(pred_mask)
            binary_mask1[pred_mask > 0.5] = 1
            binary_mask1[pred_mask <= 0.5] = 0

            # 计算Dice系数
            intersection = (pred_mask * mask_tensor).sum()
            dice = (2. * intersection) / (pred_mask.sum() + mask_tensor.sum() + 1e-8)

            # 计算IoU
            union = (pred_mask + mask_tensor).sum() - intersection
            iou = intersection / (union + 1e-8)

            return dice.item(), iou.item()

    def run_experiment(self, original_image, original_mask):
        """
        运行完整实验流程
        :param original_image: 原始输入图像 (H,W,C) numpy数组 [0,1]
        :param original_mask: 原始分割mask (H,W) numpy数组 [0,1]
        :return: 实验结果字典
        """
        results = {}
        epsilons = [0.01, 0.02, 0.03, 0.04]
        qualities = [0,100, 75, 50]

        # 转换为tensor并添加batch维度
        image_tensor = original_image
        mask_tensor = original_mask

        # 原始性能
        orig_dice, orig_iou = self.evaluate_model(image_tensor, mask_tensor)
        # results['original'] = {'dice': orig_dice, 'iou': orig_iou}

        for quality in qualities:
            quality_results = {}
            
            if quality==0:#如果为0，输入无压缩的原图
                # compressed_image = image_tensor
                compressed_tensor = image_tensor
            else:# 应用JPEG压缩
                compressed_image = self.jpeg_compress(original_image, quality)
                compressed_tensor = torch.from_numpy(compressed_image).float().permute(2, 0, 1).unsqueeze(0).to(self.device)

            # 评估压缩后的性能
            comp_dice, comp_iou = self.evaluate_model(compressed_tensor, mask_tensor)
            quality_results['epsilon_0'] = {'dice': comp_dice, 'iou': comp_iou}

            for epsilon in epsilons:
                # 生成对抗样本
                perturbed_image = self.fgsm_attack(compressed_tensor, mask_tensor, epsilon)

                # 评估对抗样本上的性能
                pert_dice, pert_iou = self.evaluate_model(perturbed_image, mask_tensor)
                quality_results[f'epsilon_{epsilon}'] = {
                    'dice': pert_dice,
                    'iou': pert_iou,
                    # 'delta_dice': comp_dice - pert_dice,
                    # 'delta_iou': comp_iou - pert_iou
                }

            results[quality] = quality_results
            

        return results

    def visualize_results(self, results):
        """
        可视化实验结果
        :param results: 实验结果字典
        """
        epsilons = [0,0.01, 0.02, 0.03, 0.04]
        qualities = ['Quality original','Quality 100', 'Quality 75', 'Quality 50']

        plt.figure(figsize=(15, 8))

        # jpeg压缩iou变化
        plt.subplot(1, 2, 1)
        jpeg_compress_dices = []
        # plt.plot(0, results['original']['dice'], label=f'original_dice', marker='o')
        for res,label in zip(results,qualities):
            plt.plot(epsilons, res[0], label=label, marker='o')
            # jpeg_compress_dices.append(results[quality]['compressed']['dice'])
            # for quality in qualities:
                # if quality==0:
                    # plt.plot(quality, res[key], label=f'Quality original', marker='o')
                # else:
                    # plt.plot(quality, res[key], label=f'Quality {quality}', marker='o')


        plt.title('Dice JPEG Compressed')
        plt.xlabel('FGSM Epsilon')
        plt.ylabel('Dice')
        plt.legend()

        # jpeg压缩变化
        plt.subplot(1, 2, 2)
        # plt.plot(0, results['original']['iou'], label=f'original_iou', marker='o')
        for res,label in zip(results,qualities):
            plt.plot(epsilons, res[1], label=label, marker='o')

        plt.title('Iou JPEG Compressed')
        plt.xlabel('FGSM Epsilon')
        plt.ylabel('Iou')
        plt.legend()
        #
        # # Dice系数变化
        # plt.subplot(1, 4, 3)
        # for quality in qualities:
        #     delta_dices = []
        #     for epsilon in epsilons:
        #         delta_dices.append(results[quality][f'epsilon_{epsilon}']['dice'])
        #     if quality==0:
        #         plt.plot(epsilons, delta_dices, label=f'Quality original', marker='o')
        #     else:
        #         plt.plot(epsilons, delta_dices, label=f'Quality {quality}', marker='o')
        #
        # plt.title('Dice difference')
        # plt.xlabel('FGSM Epsilon')
        # plt.ylabel('Dice')
        # plt.legend()
        #
        # # IoU变化
        # plt.subplot(1, 4, 4)
        # for quality in qualities:
        #     delta_ious = []
        #
        #     for epsilon in epsilons:
        #         delta_ious.append(results[quality][f'epsilon_{epsilon}']['iou'])
        #     if quality == 0:
        #         plt.plot(epsilons, delta_ious, label=f'Quality original', marker='o')
        #     else:
        #         plt.plot(epsilons, delta_ious, label=f'Quality {quality}', marker='o')
        #
        # plt.title('IoU difference')
        # plt.xlabel('FGSM Epsilon')
        # plt.ylabel('IoU')
        # plt.legend()

        plt.tight_layout()
        plt.show()


# 修正后的示例用法
if __name__ == "__main__":
    # 假设我们有一个简单的二值分割模型
    class DummySegModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(16, 1, kernel_size=1)

        def forward(self, x):
            x = torch.relu(self.conv1(x))
            return self.conv2(x)


    model = DummySegModel()
    tester = BinarySegmentationRobustnessTest(model)

    # 修正后的测试图像和mask生成方式
    test_image = np.random.rand(256, 256, 3)  # 随机RGB图像
    test_mask = np.random.rand(256, 256)  # 随机浮点数mask [0,1)
    test_mask = (test_mask > 0.5).astype(np.float32)  # 二值化为0和1

    # 运行实验
    results = tester.run_experiment(test_image, test_mask)

    # 可视化结果
    tester.visualize_results(results)
