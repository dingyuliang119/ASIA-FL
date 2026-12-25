import os
import shutil
from pathlib import Path
def simple_image_search(search_text, folders, destination):
    """
    增强版简单搜索函数
    """
    import os
    from pathlib import Path

    # 图片格式
    formats = {'.jpg', '.jpeg', '.png'}

    # 确保目标文件夹存在
    Path(destination).mkdir(exist_ok=True)

    found_count = 0

    for folder in folders:
        folder_path = Path(folder)

        # 检查文件夹是否存在
        if not folder_path.exists():
            print(f"警告: 文件夹不存在 {folder}")
            continue

        # 遍历所有文件
        for file_path in folder_path.rglob('*'):
            if (file_path.is_file() and
                    file_path.suffix.lower() in formats and
                    search_text.lower() in file_path.name.lower()):
                # 直接复制，不处理重名（简单版）
                target_path = Path(destination) / file_path.name
                shutil.copy2(file_path, target_path)

                found_count += 1
                print(f"找到: {file_path.name}")

    return found_count


def quick_delete_images(folders, keywords, backup=False):
    """极简版本图片删除函数"""
    from pathlib import Path
    import shutil

    # 创建备份目录
    if backup:
        Path('backup').mkdir(exist_ok=False)

    deleted = []
    
    for file in Path(folders).rglob('*'):
        if file.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            if keywords in file.name.lower():
                # os.remove(file)
                print(f"删除: {file}")

    print(f"删除了 {len(deleted)} 个文件")
    return deleted
# 极简使用
if __name__ == "__main__":
    # count = simple_image_search(
    #     "mask",  # 搜索词
    #     ["/home/qibing/文档/pro/MSSKD/MSSKD-PRO/HR-MSD_EEM_SAM_FAM_FANXIU/data_dir/IMD/fake"],  # 搜索文件夹
    #     "/home/qibing/文档/pro/MSSKD/MSSKD-PRO/HR-MSD_EEM_SAM_FAM_FANXIU/data_dir/IMD/mask"  # 目标文件夹
    # )
    # print(f"共找到 {count} 个文件")

    quick_delete_images('/home/qibing/文档/pro/MSSKD/MSSKD-PRO/HR-MSD_EEM_SAM_FAM_FANXIU/data_dir/IMD2020/fake','mask')