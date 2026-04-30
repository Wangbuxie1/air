"""
Step 3: 合并三种天气数据集并生成 YOLO data.yaml
将 clear/fog/rain 三种天气图像+标注合并到统一 train/val 目录
"""
import os
import glob
import shutil
from pathlib import Path

OUT_BASE = 'E:/run/dataset'


def merge_weather_splits():
    total = {'train': 0, 'val': 0}

    for split in ['train', 'val']:
        merged_img_dir = os.path.join(OUT_BASE, 'images_merged', split)
        merged_lbl_dir = os.path.join(OUT_BASE, 'labels_merged', split)
        os.makedirs(merged_img_dir, exist_ok=True)
        os.makedirs(merged_lbl_dir, exist_ok=True)

        for weather in ['clear', 'fog', 'rain']:
            img_dir = os.path.join(OUT_BASE, 'images', split, weather)
            lbl_dir = os.path.join(OUT_BASE, 'labels', split, weather)

            if not os.path.isdir(img_dir):
                print(f'  [跳过] 目录不存在: {img_dir}')
                continue

            img_files = glob.glob(os.path.join(img_dir, '*.png'))
            for img_path in img_files:
                stem = Path(img_path).stem
                # 加天气前缀避免同名覆盖
                new_name = f'{weather}_{Path(img_path).name}'
                new_img  = os.path.join(merged_img_dir, new_name)
                new_lbl  = os.path.join(merged_lbl_dir, f'{weather}_{stem}.txt')

                shutil.copy2(img_path, new_img)

                lbl_src = os.path.join(lbl_dir, stem + '.txt')
                if os.path.exists(lbl_src):
                    shutil.copy2(lbl_src, new_lbl)

                total[split] += 1

        print(f'  [{split}] 合并完成: {total[split]} 张')

    return total


def write_yaml(total):
    yaml_path = os.path.join(OUT_BASE, 'runway.yaml')
    train_dir = os.path.join(OUT_BASE, 'images_merged', 'train').replace('\\', '/')
    val_dir   = os.path.join(OUT_BASE, 'images_merged', 'val').replace('\\', '/')

    content = f"""# Runway Detection Dataset (3-weather augmented)
# 总训练集: {total['train']} 张 (晴天 + 雾天 + 雨天)
# 总验证集: {total['val']} 张

path: {OUT_BASE.replace(chr(92), '/')}
train: {train_dir}
val:   {val_dir}

nc: 1
names:
  0: runway
"""
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'\n  YAML 已保存: {yaml_path}')
    print(f'  内容:\n{content}')


if __name__ == '__main__':
    print('=' * 60)
    print('Step 3: 合并三种天气数据集')
    print('=' * 60)
    total = merge_weather_splits()
    write_yaml(total)
    print('完成！')
