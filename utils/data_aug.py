from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import random
from typing import Tuple


class PILAugmentor:
    def __init__(self):
        """初始化PIL图像增强器"""
        self.rng = random.Random()

    def augment(self, image: Image.Image,
                contrast_range: Tuple[float, float] = (0.8, 1.2),
                blur_prob: float = 0.5,
                blur_radius_range: Tuple[int, int] = (1, 3),
                misalign_prob: float = 0.3,
                misalign_range: Tuple[int, int] = (1, 5),
                copy_move_prob: float = 0.2,
                copy_move_scale_range: Tuple[float, float] = (0.8, 1.2)) -> Image.Image:
        """
        PIL图像综合数据增强

        参数:
            image: PIL Image对象
            contrast_range: 对比度调整范围 (min, max)
            blur_prob: 应用模糊的概率
            blur_radius_range: 模糊半径范围 (min, max)
            misalign_prob: 应用错位的概率
            misalign_range: 错位像素范围 (min, max)
            copy_move_prob: 应用复制移动的概率
            copy_move_scale_range: 复制移动缩放范围 (min, max)

        返回:
            增强后的PIL Image对象
        """
        # 转换为RGB模式(确保处理彩色图像)
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # 复制原始图像
        augmented = image.copy()

        # 随机选择增强区域 (占图像20%-40%)
        w, h = image.size
        region_size = self.rng.randint(int(w * 0.2), int(w * 0.4))
        x1 = self.rng.randint(0, w - region_size - 1)
        y1 = self.rng.randint(0, h - region_size - 1)
        x2 = x1 + region_size
        y2 = y1 + region_size

        # 提取增强区域
        region = image.crop((x1, y1, x2, y2)).copy()

        # 1. 对比度调整
        contrast_factor = self.rng.uniform(*contrast_range)
        region = self._adjust_contrast(region, contrast_factor)

        # 2. 随机模糊
        if self.rng.random() < blur_prob:
            radius = self.rng.randint(*blur_radius_range)
            region = self._apply_blur(region, radius)

        # 3. 随机错位
        if self.rng.random() < misalign_prob:
            pixels = self.rng.randint(*misalign_range)
            region = self._apply_misalignment(region, pixels)

        # 4. 随机复制移动
        if self.rng.random() < copy_move_prob:
            scale = self.rng.uniform(*copy_move_scale_range)
            augmented = self._apply_copy_move(augmented, region,
                                              (x1, y1, x2, y2), scale)
        else:
            # 普通粘贴
            augmented.paste(region, (x1, y1, x2, y2))

        return augmented

    def _adjust_contrast(self, img: Image.Image, factor: float) -> Image.Image:
        """调整图像对比度"""
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)

    def _apply_blur(self, img: Image.Image, radius: int) -> Image.Image:
        """应用高斯模糊"""
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    def _apply_misalignment(self, img: Image.Image, pixels: int) -> Image.Image:
        """应用错位效果"""
        w, h = img.size
        direction = self.rng.choice(['top', 'bottom', 'left', 'right'])

        # 转换为numpy数组处理
        img_array = np.array(img)
        misaligned = np.zeros_like(img_array)

        if direction == 'top':
            misaligned[:-pixels] = img_array[pixels:]
        elif direction == 'bottom':
            misaligned[pixels:] = img_array[:-pixels]
        elif direction == 'left':
            misaligned[:, :-pixels] = img_array[:, pixels:]
        else:  # right
            misaligned[:, pixels:] = img_array[:, :-pixels]

        return Image.fromarray(misaligned)

    def _apply_copy_move(self, img: Image.Image, region: Image.Image,
                         original_coords: Tuple[int, int, int, int],
                         scale: float) -> Image.Image:
        """应用复制移动效果"""
        x1, y1, x2, y2 = original_coords
        w, h = region.size

        # 缩放区域
        new_w, new_h = int(w * scale), int(h * scale)
        scaled_region = region.resize((new_w, new_h))

        # 计算新位置 (确保在图像范围内)
        img_w, img_h = img.size
        max_offset_x = img_w - new_w - x1
        max_offset_y = img_h - new_h - y1

        if max_offset_x <= 0 or max_offset_y <= 0:
            return img

        offset_x = self.rng.randint(10, max_offset_x)
        offset_y = self.rng.randint(10, max_offset_y)

        # 在原位置和新位置都粘贴
        img.paste(region, (x1, y1, x1 + w, y1 + h))
        img.paste(scaled_region, (x1 + offset_x, y1 + offset_y,
                                  x1 + offset_x + new_w, y1 + offset_y + new_h))

        return img


# 测试用例
if __name__ == "__main__":
    # 创建增强器实例
    augmentor = PILAugmentor()

    # 创建测试图像
    img = Image.new('RGB', (256, 256), color=(100, 150, 200))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 200, 200], fill=(0, 255, 0))

    # 应用数据增强
    augmented_img = augmentor.augment(
        img,
        contrast_range=(0.5, 1.8),
        blur_prob=0.7,
        blur_radius_range=(1, 3),
        misalign_prob=0.5,
        misalign_range=(2, 5),
        copy_move_prob=0.4,
        copy_move_scale_range=(0.7, 1.3)
    )

    # 保存结果
    img.save('original_pil.png')
    augmented_img.save('augmented_pil.png')
    print("PIL数据增强完成，结果已保存为 'augmented_pil.png'")
