#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


def compute_and_save_fft(input_root, output_root):
  """读取指定目录下的所有图像，计算其对数幅度频谱图，并保持原有目录结构保存。"""
  input_path = Path(input_root)
  output_path = Path(output_root)

  # 支持的图像格式后缀
  valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

  # 递归获取所有图片文件
  image_files = [
      p for p in input_path.glob("**/*") if p.suffix.lower() in valid_extensions
  ]

  print(f"开始处理目录: {input_root}，共发现 {len(image_files)} 张图片...")

  for img_path in tqdm(image_files):
    # 计算相对路径，以便在输出目录中复现相同的子文件夹结构
    rel_path = img_path.relative_to(input_path)
    out_img_path = output_path / rel_path

    # 创建目标子目录
    out_img_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 读取图像（转为单通道灰度图进行FFT分析）
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
      print(f"警告: 无法读取图片，可能已损坏: {img_path}")
      continue

    # 2. 转换为浮点型以提高计算精度
    img_float = np.float32(img)

    # 3. 二维快速傅里叶变换 (2D FFT) 并将低频成分移至中心
    fft_shifted = np.fft.fftshift(np.fft.fft2(img_float))

    # 4. 计算对数幅度谱 (Log-magnitude spectrum)
    # 使用 np.log1p (log(1 + |X|)) 来压缩高低频能量的巨大差距
    magnitude_spectrum = np.log1p(np.abs(fft_shifted))

    # 5. 归一化到 0 ~ 255 并转换为 uint8，方便保存为图像
    magnitude_spectrum = cv2.normalize(
        magnitude_spectrum, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
    )
    magnitude_spectrum = np.uint8(magnitude_spectrum)

    # 6. 保存频域图
    cv2.imwrite(str(out_img_path), magnitude_spectrum)

  print(f"完成！频域谱已保存至: {output_root}\n")


if __name__ == "__main__":
  # 定义您的数据集路径
  train_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train"
  val_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val`".strip("`")

  # 定义对应的频域输出路径
  train_fft_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft"
  val_fft_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val_fft"

  # 批量处理训练集和验证集
  compute_and_save_fft(train_dir, train_fft_dir)
  compute_and_save_fft(val_dir, val_fft_dir)


# In[2]:


import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# -------------------------------------------------------------------------
# 1. 预处理 Transform 配置 (针对 ResNet-50 统一尺寸与归一化)
# -------------------------------------------------------------------------

# 空间域（RGB）图像预处理
spatial_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),  # 训练集可加适度增强
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

spatial_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 频域（FFT）图像预处理（保持几何一致，转为三通道匹配 ResNet 输入）
fft_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),  # 与空间域镜像同步或独立均可
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

fft_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------------------------------------------------------------
# 2. 双分支自定义 Dataset 类
# -------------------------------------------------------------------------

class DualDomainDataset(Dataset):
    """
    双分支数据集：同时加载空间域图像及其对应的频域谱图。
    假设目录结构示例：
        spatial_dir:  .../train/real/xxx.jpg, .../train/tampered/yyy.jpg
        fft_dir:      .../train_fft/real/xxx.jpg, .../train_fft/tampered/yyy.jpg
    """
    def __init__(self, spatial_dir, fft_dir, spatial_transform=None, fft_transform=None):
        self.spatial_dir = Path(spatial_dir)
        self.fft_dir = Path(fft_dir)
        self.spatial_transform = spatial_transform
        self.fft_transform = fft_transform

        self.valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.samples = []
        self.class_to_idx = {}

        # 自动推断类别标签（按子文件夹名称）
        subdirs = sorted([d for d in self.spatial_dir.iterdir() if d.is_dir()])
        for idx, subdir in enumerate(subdirs):
            self.class_to_idx[subdir.name] = idx

        # 扫描并配对空间域与频域路径
        for class_name, class_idx in self.class_to_idx.items():
            spatial_class_path = self.spatial_dir / class_name
            fft_class_path = self.fft_dir / class_name

            for img_path in spatial_class_path.glob('*'):
                if img_path.suffix.lower() in self.valid_exts:
                    rel_path = img_path.relative_to(spatial_class_path)
                    fft_path = fft_class_path / rel_path

                    if fft_path.exists():
                        self.samples.append((img_path, fft_path, class_idx))
                    else:
                        print(f"[警告] 找不到匹配的频域图像: {fft_path}")

        print(f"成功加载数据集: 来自 {spatial_dir}，共 {len(self.samples)} 组双域样本，类别: {self.class_to_idx}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        spatial_path, fft_path, label = self.samples[idx]

        # 读取图片并转为 RGB 3通道模式
        spatial_img = Image.open(spatial_path).convert('RGB')
        fft_img = Image.open(fft_path).convert('RGB')

        # 应用预处理 Transforms
        if self.spatial_transform:
            spatial_img = self.spatial_transform(spatial_img)
        if self.fft_transform:
            fft_img = self.fft_transform(fft_img)

        return spatial_img, fft_img, torch.tensor(label, dtype=torch.long)


# -------------------------------------------------------------------------
# 3. 快捷构建 DataLoader 函数（方便主程序与 GUI 快速调用）
# -------------------------------------------------------------------------

def get_dual_domain_dataloaders(spatial_train, fft_train, spatial_val, fft_val, batch_size=16, num_workers=2):
    """
    一步构建训练集与验证集的 DataLoader
    """
    train_dataset = DualDomainDataset(
        spatial_dir=spatial_train,
        fft_dir=fft_train,
        spatial_transform=spatial_train_transform,
        fft_transform=fft_train_transform
    )

    val_dataset = DualDomainDataset(
        spatial_dir=spatial_val,
        fft_dir=fft_val,
        spatial_transform=spatial_val_transform,
        fft_transform=fft_val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


# -------------------------------------------------------------------------
# 模块自测（直接运行本脚本可检验读取是否正常）
# -------------------------------------------------------------------------
if __name__ == "__main__":
    train_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train"
    train_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft"
    val_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val"
    val_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val_fft"

    print("测试预处理与 Dataset 构建...")
    train_loader, val_loader = get_dual_domain_dataloaders(
        train_spatial, train_fft, val_spatial, val_fft, batch_size=4, num_workers=0
    )

    for spatial_b, fft_b, labels_b in train_loader:
        print(f"空间域 Batch 维度: {spatial_b.shape}")  # [B, 3, 224, 224]
        print(f"频域 Batch 维度:   {fft_b.shape}")      # [B, 3, 224, 224]
        print(f"标签 Batch 维度:   {labels_b.shape}")   # [B]
        break


# In[3]:


import torch
import torch.nn as nn
import torchvision.models as models


# -------------------------------------------------------------------------
# 1. CBAM 注意力模块定义
# -------------------------------------------------------------------------

class ChannelAttention(nn.Module):
    """通道注意力机制"""
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享的多层感知机 (MLP)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力机制"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), "kernel_size 必须为 3 或 7"
        padding = 3 if kernel_size == 7 else 1
        
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 沿着通道维度计算平均池化和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(x_cat)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """组合通道与空间注意力的 CBAM 模块"""
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        # 先进行通道注意力加权，再进行空间注意力加权
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# -------------------------------------------------------------------------
# 2. ResNet-50 特征提取骨干网（保留空间分辨率 7x7）
# -------------------------------------------------------------------------

class ResNet50Backbone(nn.Module):
    """移除全局平均池化和全连接层的 ResNet-50，用于提取富含空间信息的特征图"""
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        
        # 截取到 layer4，输出维度通常为 [B, 2048, H/32, W/32]
        self.features = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

    def forward(self, x):
        return self.features(x)


# -------------------------------------------------------------------------
# 3. 双分支 CBAM 篡改特征提取主网络
# -------------------------------------------------------------------------

class DualDomainCBAMNet(nn.Module):
    """双分支网络：空间域分支 + 频域分支 + CBAM 注意力增强"""
    def __init__(self, pretrained=True):
        super().__init__()
        # 空间域与频域各自独立的特征提取骨干
        self.spatial_backbone = ResNet50Backbone(pretrained=pretrained)
        self.fft_backbone = ResNet50Backbone(pretrained=pretrained)
        
        # 针对 ResNet-50 layer4 输出通道数（2048）配置 CBAM 模块
        self.spatial_cbam = CBAM(in_planes=2048)
        self.fft_cbam = CBAM(in_planes=2048)

    def forward(self, spatial_img, fft_img):
        # 1. 提取双域高维特征图 [B, 2048, 7, 7]
        spatial_feat = self.spatial_backbone(spatial_img)
        fft_feat = self.fft_backbone(fft_img)
        
        # 2. 通过 CBAM 过滤无关干扰，增强判别性篡改特征
        spatial_feat_refined = self.spatial_cbam(spatial_feat)
        fft_feat_refined = self.fft_cbam(fft_feat)
        
        return spatial_feat_refined, fft_feat_refined


# -------------------------------------------------------------------------
# 模块自测
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("测试双分支 CBAM 特征提取网络...")
    model = DualDomainCBAMNet(pretrained=False) # 测试时关闭预训练以快速加载
    
    # 模拟输入 Batch: 2张图片，3通道，224x224尺寸
    dummy_spatial = torch.randn(2, 3, 224, 224)
    dummy_fft = torch.randn(2, 3, 224, 224)
    
    s_out, f_out = model(dummy_spatial, dummy_fft)
    print(f"空间域增强特征维度: {s_out.shape}")  # 应为 torch.Size([2, 2048, 7, 7])
    print(f"频域增强特征维度:   {f_out.shape}")  # 应为 torch.Size([2, 2048, 7, 7])


# In[4]:


import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

# 导入前面步骤编写的模块
from dual_cbam import DualDomainCBAMNet
from preprocess import get_dual_domain_dataloaders


# -------------------------------------------------------------------------
# 1. 动态自适应特征融合模块（确保空间域与频域相对平衡）
# -------------------------------------------------------------------------

class DynamicBalancedFusion(nn.Module):
    """根据输入图像内容动态计算空间域与频域的融合权重"""
    def __init__(self, channels=2048):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # 门控网络：输入双通道拼接特征，输出双域权重 Logits
        self.gating_fc = nn.Sequential(
            nn.Linear(channels * 2, channels // 8),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 8, 2)
        )
        
        # 将偏置初始化为 0，使初始权重接近 [0.5, 0.5]，实现平衡起步
        nn.init.constant_(self.gating_fc[-1].bias, 0.0)

    def forward(self, spatial_feat, fft_feat):
        b, c, h, w = spatial_feat.shape
        
        # 全局平均池化压缩为紧凑描述符
        s_pool = self.pool(spatial_feat).view(b, c)
        f_pool = self.pool(fft_feat).view(b, c)
        
        # 拼接双域特征 [B, 2*C]
        combined = torch.cat([s_pool, f_pool], dim=1)
        
        # 计算动态权重 logits
        logits = self.gating_fc(combined)  # [B, 2]
        
        # Softmax 归一化，保证权重和为 1 且互补平衡
        weights = torch.softmax(logits, dim=1)  # [B, 2]
        
        w_spatial = weights[:, 0].view(b, 1, 1, 1)
        w_fft = weights[:, 1].view(b, 1, 1, 1)
        
        # 动态加权融合
        fused_feat = w_spatial * spatial_feat + w_fft * fft_feat
        
        return fused_feat, w_spatial.mean().item(), w_fft.mean().item()


# -------------------------------------------------------------------------
# 2. 完整图像篡改分类网络
# -------------------------------------------------------------------------

class EnvironmentalTamperNet(nn.Module):
    """双分支 CBAM + 动态融合 + 分类头"""
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.backbone = DualDomainCBAMNet(pretrained=pretrained)
        self.fusion = DynamicBalancedFusion(channels=2048)
        
        # 全局池化与最终分类器
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, spatial_img, fft_img):
        # 1. 提取双域特征并经 CBAM 增强
        spatial_feat, fft_feat = self.backbone(spatial_img, fft_img)
        
        # 2. 动态平衡融合
        fused_feat, w_s, w_f = self.fusion(spatial_feat, fft_feat)
        
        # 3. 分类预测
        x = self.global_pool(fused_feat)
        out = self.classifier(x)
        
        return out, w_s, w_f


# -------------------------------------------------------------------------
# 3. 训练与验证主程序
# -------------------------------------------------------------------------

def train_model():
    # 设备配置 (支持 Mac MPS 硬件加速或 CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("使用 Apple Silicon MPS 加速训练！")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("使用 CUDA GPU 加速训练！")
    else:
        device = torch.device("cpu")
        print("使用 CPU 进行训练。")

    # 数据集路径定义
    train_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train"
    train_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft"
    val_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val"
    val_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val_fft"

    # 加载 DataLoader (可根据电脑显存调整 batch_size)
    print("正在加载数据集...")
    train_loader, val_loader = get_dual_domain_dataloaders(
        train_spatial, train_fft, val_spatial, val_fft, batch_size=8, num_workers=2
    )

    # 实例化模型、损失函数、优化器
    model = EnvironmentalTamperNet(num_classes=2, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

    num_epochs = 15
    best_val_acc = 0.0
    save_path = "best.pth"

    print(f"\n开始训练，共计 {num_epochs} 个 Epoch...")

    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] 训练")
        for spatial_imgs, fft_imgs, labels in loop:
            spatial_imgs = spatial_imgs.to(device)
            fft_imgs = fft_imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * spatial_imgs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            loop.set_postfix(loss=loss.item(), w_spatial=f"{w_s:.2f}", w_fft=f"{w_f:.2f}")

        scheduler.step()
        train_epoch_loss = train_loss / train_total
        train_epoch_acc = train_correct / train_total

        # --- 验证阶段 ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for spatial_imgs, fft_imgs, labels in val_loader:
                spatial_imgs = spatial_imgs.to(device)
                fft_imgs = fft_imgs.to(device)
                labels = labels.to(device)

                outputs, _, _ = model(spatial_imgs, fft_imgs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * spatial_imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_epoch_loss = val_loss / val_total
        val_epoch_acc = val_correct / val_total

        print(f"Epoch {epoch+1} 结果 -> "
              f"Train Loss: {train_epoch_loss:.4f} | Train Acc: {train_epoch_acc:.4f} || "
              f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f}")

        # --- 保存最优模型 (best.pth) ---
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            torch.save(model.state_dict(), save_path)
            print(f"🎯 验证集准确率提升！已成功保存最优模型至: {save_path} (Acc: {best_val_acc:.4f})")

    print("\n训练全部完成！最优模型已保存在当前目录下为 best.pth")


if __name__ == "__main__":
    train_model()


# In[7]:


import os
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
from tqdm import tqdm


# =========================================================================
# 1. 预处理与 Dataset 模块
# =========================================================================

spatial_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

spatial_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

fft_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

fft_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class DualDomainDataset(Dataset):
    """双分支数据集：同时加载空间域图像及其对应的频域谱图"""
    def __init__(self, spatial_dir, fft_dir, spatial_transform=None, fft_transform=None):
        self.spatial_dir = Path(spatial_dir)
        self.fft_dir = Path(fft_dir)
        self.spatial_transform = spatial_transform
        self.fft_transform = fft_transform

        self.valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.samples = []
        self.class_to_idx = {}

        subdirs = sorted([d for d in self.spatial_dir.iterdir() if d.is_dir()])
        for idx, subdir in enumerate(subdirs):
            self.class_to_idx[subdir.name] = idx

        for class_name, class_idx in self.class_to_idx.items():
            spatial_class_path = self.spatial_dir / class_name
            fft_class_path = self.fft_dir / class_name

            for img_path in spatial_class_path.glob('*'):
                if img_path.suffix.lower() in self.valid_exts:
                    rel_path = img_path.relative_to(spatial_class_path)
                    fft_path = fft_class_path / rel_path

                    if fft_path.exists():
                        self.samples.append((img_path, fft_path, class_idx))

        print(f"成功加载数据集: 来自 {spatial_dir}，共 {len(self.samples)} 组双域样本，类别: {self.class_to_idx}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        spatial_path, fft_path, label = self.samples[idx]

        spatial_img = Image.open(spatial_path).convert('RGB')
        fft_img = Image.open(fft_path).convert('RGB')

        if self.spatial_transform:
            spatial_img = self.spatial_transform(spatial_img)
        if self.fft_transform:
            fft_img = self.fft_transform(fft_img)

        return spatial_img, fft_img, torch.tensor(label, dtype=torch.long)


# =========================================================================
# 2. CBAM 注意力与 ResNet-50 骨干网模块
# =========================================================================

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return (x * self.ca(x)) * self.sa(x * self.ca(x))


class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )

    def forward(self, x):
        return self.features(x)


class DualDomainCBAMNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.spatial_backbone = ResNet50Backbone(pretrained=pretrained)
        self.fft_backbone = ResNet50Backbone(pretrained=pretrained)
        self.spatial_cbam = CBAM(in_planes=2048)
        self.fft_cbam = CBAM(in_planes=2048)

    def forward(self, spatial_img, fft_img):
        return self.spatial_cbam(self.spatial_backbone(spatial_img)), \
               self.fft_cbam(self.fft_backbone(fft_img))


# =========================================================================
# 3. 动态自适应特征融合模块
# =========================================================================

class DynamicBalancedFusion(nn.Module):
    def __init__(self, channels=2048):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gating_fc = nn.Sequential(
            nn.Linear(channels * 2, channels // 8),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 8, 2)
        )
        nn.init.constant_(self.gating_fc[-1].bias, 0.0)

    def forward(self, spatial_feat, fft_feat):
        b, c, h, w = spatial_feat.shape
        combined = torch.cat([self.pool(spatial_feat).view(b, c), self.pool(fft_feat).view(b, c)], dim=1)
        weights = torch.softmax(self.gating_fc(combined), dim=1)
        
        w_spatial = weights[:, 0].view(b, 1, 1, 1)
        w_fft = weights[:, 1].view(b, 1, 1, 1)
        
        fused_feat = w_spatial * spatial_feat + w_fft * fft_feat
        return fused_feat, w_spatial.mean().item(), w_fft.mean().item()


class EnvironmentalTamperNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.backbone = DualDomainCBAMNet(pretrained=pretrained)
        self.fusion = DynamicBalancedFusion(channels=2048)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, spatial_img, fft_img):
        spatial_feat, fft_feat = self.backbone(spatial_img, fft_img)
        fused_feat, w_s, w_f = self.fusion(spatial_feat, fft_feat)
        out = self.classifier(self.global_pool(fused_feat))
        return out, w_s, w_f


# =========================================================================
# 4. 主训练函数 (num_workers=0 适配 Jupyter，轮次设为 25)
# =========================================================================

def train_model():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("使用 Apple Silicon MPS 加速训练！")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("使用 CUDA GPU 加速训练！")
    else:
        device = torch.device("cpu")
        print("使用 CPU 进行训练。")

    train_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train"
    train_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft"
    val_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val"
    val_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val_fft"

    print("正在加载数据集...")
    train_dataset = DualDomainDataset(train_spatial, train_fft, spatial_train_transform, fft_train_transform)
    val_dataset = DualDomainDataset(val_spatial, val_fft, spatial_val_transform, fft_val_transform)

    # 关键修改：Jupyter 环境下 num_workers 必须设为 0 以防多进程报错
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    model = EnvironmentalTamperNet(num_classes=2, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=8, gamma=0.1)

    num_epochs = 25  # 按照您的要求设为 25 轮
    best_val_acc = 0.0
    save_path = "best_best.pth"  # 已修改为您的命名要求

    print(f"\n开始训练，共计 {num_epochs} 个 Epoch...")

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] 训练")
        for spatial_imgs, fft_imgs, labels in loop:
            spatial_imgs, fft_imgs, labels = spatial_imgs.to(device), fft_imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * spatial_imgs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            loop.set_postfix(loss=loss.item(), w_spatial=f"{w_s:.2f}", w_fft=f"{w_f:.2f}")

        scheduler.step()
        train_epoch_acc = train_correct / train_total

        # 验证阶段
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for spatial_imgs, fft_imgs, labels in val_loader:
                spatial_imgs, fft_imgs, labels = spatial_imgs.to(device), fft_imgs.to(device), labels.to(device)
                outputs, _, _ = model(spatial_imgs, fft_imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * spatial_imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_epoch_acc = val_correct / val_total
        print(f"Epoch {epoch+1}/{num_epochs} 结束 -> Train Acc: {train_epoch_acc:.4f} || Val Acc: {val_epoch_acc:.4f}")

        # 保存最优模型 best_best.pth
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            torch.save(model.state_dict(), save_path)
            print(f"🎯 验证集准确率提升！最优模型已保存至: {save_path} (Acc: {best_val_acc:.4f})")


# In[8]:


import torch

print("检查设备和数据加载...")
print(f"当前使用的设备: {device}")
print(f"训练集 Batch 总数: {len(train_loader)}")

# 手动测试获取一个 Batch，看看能不能正常读出数据
try:
  for spatial_b, fft_b, label_b in train_loader:
    print(f"成功获取第一个 Batch！")
    print(f"空间域形状: {spatial_b.shape}, 标签: {label_b}")
    break
except Exception as e:
  print(f"获取数据时出错: {e}")

# 开始一个 Epoch 的简单测试
print("\n开始单轮测试训练...")
model.train()
for epoch in range(1):
  for i, (spatial_imgs, fft_imgs, labels) in enumerate(train_loader):
    spatial_imgs = spatial_imgs.to(device)
    fft_imgs = fft_imgs.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    print(
        f"Batch [{i+1}/{len(train_loader)}] -> Loss: {loss.item():.4f} |"
        f" w_spatial: {w_s:.2f}, w_fft: {w_f:.2f}"
    )
    break  # 只测试前一个 Batch，看看能不能跑通


# In[9]:


import torch
from torch.utils.data import DataLoader

# 1. 自动检测设备
if torch.backends.mps.is_available():
  device = torch.device("mps")
  print("使用 Apple Silicon MPS 加速！")
elif torch.cuda.is_available():
  device = torch.device("cuda")
  print("使用 CUDA GPU 加速！")
else:
  device = torch.device("cpu")
  print("使用 CPU 进行训练（提示：CPU 运行 ResNet-50 首次计算需要稍等几十秒）。")

# 2. 快速重新加载 DataLoader (num_workers=0)
train_dataset = DualDomainDataset(
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/train",
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft",
    spatial_train_transform,
    fft_train_transform,
)
train_loader = DataLoader(
    train_dataset, batch_size=8, shuffle=True, num_workers=0
)

# 3. 初始化模型和优化器
model = EnvironmentalTamperNet(num_classes=2, pretrained=True).to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 4. 直接跑前 3 个 Batch 看看输出
print("\n开始测试前 3 个 Batch 的训练计算...")
model.train()
for i, (spatial_imgs, fft_imgs, labels) in enumerate(train_loader):
  spatial_imgs = spatial_imgs.to(device)
  fft_imgs = fft_imgs.to(device)
  labels = labels.to(device)

  optimizer.zero_grad()
  outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
  loss = criterion(outputs, labels)
  loss.backward()
  optimizer.step()

  print(
      f"Batch [{i+1}/3] 成功! -> Loss: {loss.item():.4f} | 空间权重 w_s: {w_s:.2f}"
      f" | 频域权重 w_f: {w_f:.2f}"
  )

  if i >= 2:  # 只测前 3 个
    break

print(
    "\n测试成功！说明模型和 CPU 计算一切正常。您可以放心运行完整的 25 轮"
    "训练。"
)


# In[11]:


import os
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
from tqdm import tqdm


# =========================================================================
# 1. 预处理与 Dataset 模块
# =========================================================================

spatial_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

spatial_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

fft_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

fft_val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class DualDomainDataset(Dataset):
    """双分支数据集：同时加载空间域图像及其对应的频域谱图"""
    def __init__(self, spatial_dir, fft_dir, spatial_transform=None, fft_transform=None):
        self.spatial_dir = Path(spatial_dir)
        self.fft_dir = Path(fft_dir)
        self.spatial_transform = spatial_transform
        self.fft_transform = fft_transform

        self.valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.samples = []
        self.class_to_idx = {}

        subdirs = sorted([d for d in self.spatial_dir.iterdir() if d.is_dir()])
        for idx, subdir in enumerate(subdirs):
            self.class_to_idx[subdir.name] = idx

        for class_name, class_idx in self.class_to_idx.items():
            spatial_class_path = self.spatial_dir / class_name
            fft_class_path = self.fft_dir / class_name

            for img_path in spatial_class_path.glob('*'):
                if img_path.suffix.lower() in self.valid_exts:
                    rel_path = img_path.relative_to(spatial_class_path)
                    fft_path = fft_class_path / rel_path

                    if fft_path.exists():
                        self.samples.append((img_path, fft_path, class_idx))

        print(f"成功加载数据集: 来自 {spatial_dir}，共 {len(self.samples)} 组双域样本，类别: {self.class_to_idx}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        spatial_path, fft_path, label = self.samples[idx]

        spatial_img = Image.open(spatial_path).convert('RGB')
        fft_img = Image.open(fft_path).convert('RGB')

        if self.spatial_transform:
            spatial_img = self.spatial_transform(spatial_img)
        if self.fft_transform:
            fft_img = self.fft_transform(fft_img)

        return spatial_img, fft_img, torch.tensor(label, dtype=torch.long)


# =========================================================================
# 2. CBAM 注意力与 ResNet-50 骨干网模块
# =========================================================================

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return (x * self.ca(x)) * self.sa(x * self.ca(x))


class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )

    def forward(self, x):
        return self.features(x)


class DualDomainCBAMNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.spatial_backbone = ResNet50Backbone(pretrained=pretrained)
        self.fft_backbone = ResNet50Backbone(pretrained=pretrained)
        self.spatial_cbam = CBAM(in_planes=2048)
        self.fft_cbam = CBAM(in_planes=2048)

    def forward(self, spatial_img, fft_img):
        return self.spatial_cbam(self.spatial_backbone(spatial_img)), \
               self.fft_cbam(self.fft_backbone(fft_img))


# =========================================================================
# 3. 动态自适应特征融合模块
# =========================================================================

class DynamicBalancedFusion(nn.Module):
    def __init__(self, channels=2048):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gating_fc = nn.Sequential(
            nn.Linear(channels * 2, channels // 8),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 8, 2)
        )
        nn.init.constant_(self.gating_fc[-1].bias, 0.0)

    def forward(self, spatial_feat, fft_feat):
        b, c, h, w = spatial_feat.shape
        combined = torch.cat([self.pool(spatial_feat).view(b, c), self.pool(fft_feat).view(b, c)], dim=1)
        weights = torch.softmax(self.gating_fc(combined), dim=1)
        
        w_spatial = weights[:, 0].view(b, 1, 1, 1)
        w_fft = weights[:, 1].view(b, 1, 1, 1)
        
        fused_feat = w_spatial * spatial_feat + w_fft * fft_feat
        return fused_feat, w_spatial.mean().item(), w_fft.mean().item()


class EnvironmentalTamperNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.backbone = DualDomainCBAMNet(pretrained=pretrained)
        self.fusion = DynamicBalancedFusion(channels=2048)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, spatial_img, fft_img):
        spatial_feat, fft_feat = self.backbone(spatial_img, fft_img)
        fused_feat, w_s, w_f = self.fusion(spatial_feat, fft_feat)
        out = self.classifier(self.global_pool(fused_feat))
        return out, w_s, w_f


# =========================================================================
# 4. 主训练函数
# =========================================================================

def train_model():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("使用 Apple Silicon MPS 加速训练！")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("使用 CUDA GPU 加速训练！")
    else:
        device = torch.device("cpu")
        print("使用 CPU 进行训练。")

    train_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train"
    train_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft"
    val_spatial = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val"
    val_fft = "/Users/menghuan/Desktop/10.25环境损害图像数据集/val_fft"

    print("正在加载数据集...")
    train_dataset = DualDomainDataset(train_spatial, train_fft, spatial_train_transform, fft_train_transform)
    val_dataset = DualDomainDataset(val_spatial, val_fft, spatial_val_transform, fft_val_transform)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    model = EnvironmentalTamperNet(num_classes=2, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=8, gamma=0.1)

    num_epochs = 25
    best_val_acc = 0.0
    save_path = "best_best.pth"

    print(f"\n开始训练，共计 {num_epochs} 个 Epoch...")

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] 训练")
        for spatial_imgs, fft_imgs, labels in loop:
            spatial_imgs, fft_imgs, labels = spatial_imgs.to(device), fft_imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * spatial_imgs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            loop.set_postfix(loss=loss.item(), w_spatial=f"{w_s:.2f}", w_fft=f"{w_f:.2f}")

        scheduler.step()
        train_epoch_acc = train_correct / train_total

        # 验证阶段
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for spatial_imgs, fft_imgs, labels in val_loader:
                spatial_imgs, fft_imgs, labels = spatial_imgs.to(device), fft_imgs.to(device), labels.to(device)
                outputs, _, _ = model(spatial_imgs, fft_imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * spatial_imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_epoch_acc = val_correct / val_total
        print(f"Epoch {epoch+1}/{num_epochs} 结束 -> Train Acc: {train_epoch_acc:.4f} || Val Acc: {val_epoch_acc:.4f}")

        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            torch.save(model.state_dict(), save_path)
            print(f"🎯 验证集准确率提升！最优模型已保存至: {save_path} (Acc: {best_val_acc:.4f})")


if __name__ == "__main__":
    train_model()


# In[13]:


import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------------
# 0. 模型定义（需要与训练时的模型结构完全一致）
# -------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return (x * self.ca(x)) * self.sa(x * self.ca(x))

class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )

    def forward(self, x):
        return self.features(x)

class DualDomainCBAMNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.spatial_backbone = ResNet50Backbone(pretrained=pretrained)
        self.fft_backbone = ResNet50Backbone(pretrained=pretrained)
        self.spatial_cbam = CBAM(in_planes=2048)
        self.fft_cbam = CBAM(in_planes=2048)

    def forward(self, spatial_img, fft_img):
        return self.spatial_cbam(self.spatial_backbone(spatial_img)), \
               self.fft_cbam(self.fft_backbone(fft_img))

class DynamicBalancedFusion(nn.Module):
    def __init__(self, channels=2048):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gating_fc = nn.Sequential(
            nn.Linear(channels * 2, channels // 8),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 8, 2)
        )
        nn.init.constant_(self.gating_fc[-1].bias, 0.0)

    def forward(self, spatial_feat, fft_feat):
        b, c, h, w = spatial_feat.shape
        combined = torch.cat([self.pool(spatial_feat).view(b, c), self.pool(fft_feat).view(b, c)], dim=1)
        weights = torch.softmax(self.gating_fc(combined), dim=1)
        
        w_spatial = weights[:, 0].view(b, 1, 1, 1)
        w_fft = weights[:, 1].view(b, 1, 1, 1)
        
        fused_feat = w_spatial * spatial_feat + w_fft * fft_feat
        return fused_feat, w_spatial.mean().item(), w_fft.mean().item()

class EnvironmentalTamperNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.backbone = DualDomainCBAMNet(pretrained=pretrained)
        self.fusion = DynamicBalancedFusion(channels=2048)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, spatial_img, fft_img):
        spatial_feat, fft_feat = self.backbone(spatial_img, fft_img)
        fused_feat, w_s, w_f = self.fusion(spatial_feat, fft_feat)
        out = self.classifier(self.global_pool(fused_feat))
        return out, w_s, w_f

# -------------------------------------------------------------------------
# 1. 自动生成测试集 FFT 频域图（如果还没有的话）
# -------------------------------------------------------------------------
test_spatial_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/test"  # 请确保您的测试集路径正确
test_fft_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/test_fft"

def generate_test_fft_if_needed(input_root, output_root):
    input_path = Path(input_root)
    output_path = Path(output_root)
    
    if output_path.exists() and any(output_path.iterdir()):
        print(f"检测到测试集频域目录已存在: {output_root}，跳过重复生成。")
        return

    print(f"正在自动生成测试集频域图到: {output_root} ...")
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_files = [p for p in input_path.glob("**/*") if p.suffix.lower() in valid_extensions]

    for img_path in tqdm(image_files, desc="生成测试集 FFT"):
        rel_path = img_path.relative_to(input_path)
        out_img_path = output_path / rel_path
        out_img_path.parent.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_float = np.float32(img)
        fft_shifted = np.fft.fftshift(np.fft.fft2(img_float))
        magnitude_spectrum = np.log1p(np.abs(fft_shifted))
        magnitude_spectrum = cv2.normalize(magnitude_spectrum, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        cv2.imwrite(str(out_img_path), np.uint8(magnitude_spectrum))
    print("测试集 FFT 频域图生成完毕！")

# 检查并生成测试集 FFT
if Path(test_spatial_dir).exists():
    generate_test_fft_if_needed(test_spatial_dir, test_fft_dir)
else:
    print(f"[提示] 请确认您的测试集路径是否正确: {test_spatial_dir}")


# -------------------------------------------------------------------------
# 2. 测试集 Dataset 定义（记录文件路径方便导出明细）
# -------------------------------------------------------------------------
class TestDualDomainDataset(Dataset):
    def __init__(self, spatial_dir, fft_dir, transform=None):
        self.spatial_dir = Path(spatial_dir)
        self.fft_dir = Path(fft_dir)
        self.transform = transform
        self.valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.samples = []
        self.class_to_idx = {}

        subdirs = sorted([d for d in self.spatial_dir.iterdir() if d.is_dir()])
        for idx, subdir in enumerate(subdirs):
            self.class_to_idx[subdir.name] = idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        for class_name, class_idx in self.class_to_idx.items():
            s_class_path = self.spatial_dir / class_name
            f_class_path = self.fft_dir / class_name
            for img_path in s_class_path.glob('*'):
                if img_path.suffix.lower() in self.valid_exts:
                    rel_path = img_path.relative_to(s_class_path)
                    fft_path = f_class_path / rel_path
                    if fft_path.exists():
                        self.samples.append((str(img_path), str(fft_path), class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s_path, f_path, label = self.samples[idx]
        s_img = Image.open(s_path).convert('RGB')
        f_img = Image.open(f_path).convert('RGB')

        if self.transform:
            s_img = self.transform(s_img)
            f_img = self.transform(f_img)

        return s_img, f_img, label, s_path


# -------------------------------------------------------------------------
# 3. 加载模型并在测试集上进行评估推理
# -------------------------------------------------------------------------
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

device = torch.device("cpu") # 延续您的 CPU 环境
test_dataset = TestDualDomainDataset(test_spatial_dir, test_fft_dir, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)

# 实例化模型结构并加载 best_best.pth
model = EnvironmentalTamperNet(num_classes=2, pretrained=False).to(device)
model.load_state_dict(torch.load("best_best.pth", map_location=device))
model.eval()

y_true = []
y_pred = []
y_probs = []
sample_records = []

print("正在测试集上进行推理评估...")
with torch.no_grad():
    for spatial_imgs, fft_imgs, labels, paths in tqdm(test_loader, desc="测试推理"):
        spatial_imgs = spatial_imgs.to(device)
        fft_imgs = fft_imgs.to(device)
        
        outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)
        
        y_true.extend(labels.numpy())
        y_pred.extend(preds.cpu().numpy())
        y_probs.extend(probs.cpu().numpy())
        
        for i in range(len(paths)):
            sample_records.append({
                "image_path": paths[i],
                "true_label": test_dataset.idx_to_class[labels[i].item()],
                "pred_label": test_dataset.idx_to_class[preds[i].item()],
                "confidence": probs[i][preds[i]].item(),
                "spatial_weight": w_s,
                "fft_weight": w_f
            })

# -------------------------------------------------------------------------
# 4. 计算各项核心指标与生成“数据test”
# -------------------------------------------------------------------------
accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')

print("\n================ 🏆 测试集评估结果报告 ================")
print(f"准确率 (Accuracy):  {accuracy * 100:.2f}%")
print(f"精确率 (Precision): {precision:.4f}")
print(f"召回率 (Recall):    {recall:.4f}")
print(f"F1 分数 (F1-Score): {f1:.4f}")
print("======================================================")

print("\n详细分类报告 (Classification Report):")
print(classification_report(y_true, y_pred, target_names=list(test_dataset.class_to_idx.keys())))

# 保存每个样本的详细预测数据到“数据test.csv”
df_test = pd.DataFrame(sample_records)
df_test.to_csv("数据test.csv", index=False, encoding="utf-8-sig")
print("\n📁 每个样本的详细数据已成功保存至: 数据test.csv")

# -------------------------------------------------------------------------
# 5. 保存混淆矩阵图（不弹出显示窗口）
# -------------------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=list(test_dataset.class_to_idx.keys()),
            yticklabels=list(test_dataset.class_to_idx.keys()))
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix - Test Set')
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()  # 关闭画布，防止弹窗并释放内存
print("📊 混淆矩阵图已成功保存为: confusion_matrix.png")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[13]:


import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------------
# 1. 提取并记录各个数据集权重的核心函数
# -------------------------------------------------------------------------
def extract_dataset_weights(loader, model, device, dataset_name="Dataset"):
    """遍历指定 DataLoader，提取每个样本的动态权重及预测结果"""
    model.eval()
    records = []
    
    with torch.no_grad():
        for spatial_imgs, fft_imgs, labels, *extra in tqdm(loader, desc=f"提取 {dataset_name} 权重"):
            spatial_imgs = spatial_imgs.to(device)
            fft_imgs = fft_imgs.to(device)
            
            # 为了获取单张样本的权重，我们需要直接调用 fusion 模块中的 weights
            # 重新走一遍前向传播以拿到 batch 中每个样本的独立权重
            spatial_feat = model.backbone.spatial_backbone(spatial_imgs)
            spatial_feat = model.backbone.spatial_cbam(spatial_feat)
            
            fft_feat = model.backbone.fft_backbone(fft_imgs)
            fft_feat = model.backbone.fft_cbam(fft_feat)
            
            # 计算动态权重
            b, c, h, w = spatial_feat.shape
            combined = torch.cat([
                model.fusion.pool(spatial_feat).view(b, c), 
                model.fusion.pool(fft_feat).view(b, c)
            ], dim=1)
            weights = torch.softmax(model.fusion.gating_fc(combined), dim=1) # [B, 2]
            
            outputs, _, _ = model(spatial_imgs, fft_imgs)
            preds = torch.argmax(outputs, dim=1)
            
            for i in range(b):
                w_s = weights[i, 0].item()
                w_f = weights[i, 1].item()
                records.append({
                    "dataset": dataset_name,
                    "true_label": labels[i].item(),
                    "pred_label": preds[i].cpu().item(),
                    "spatial_weight": w_s,
                    "fft_weight": w_f,
                    "weight_diff": abs(w_s - w_f) # 衡量双域偏好程度
                })
                
    return pd.DataFrame(records)

# -------------------------------------------------------------------------
# 2. 执行提取与数据保存
# -------------------------------------------------------------------------
device = torch.device("cpu")

# 构建三个数据集的 DataLoader (复用前面定义好的 Dataset 类与 transform)
train_dataset = DualDomainDataset(
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/train",
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft",
    spatial_train_transform, fft_train_transform
)
val_dataset = DualDomainDataset(
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/val",
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/val_fft",
    spatial_val_transform, fft_val_transform
)
test_dataset = TestDualDomainDataset(
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/test",
    "/Users/menghuan/Desktop/10.25环境损害图像数据集/test_fft",
    transform=test_transform
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

# 加载训练好的最优模型
model = EnvironmentalTamperNet(num_classes=2, pretrained=False).to(device)
model.load_state_dict(torch.load("best_best.pth", map_location=device))

print("开始提取全量数据集的动态权重分布...")
df_train_w = extract_dataset_weights(train_loader, model, device, dataset_name="Train")
df_val_w = extract_dataset_weights(val_loader, model, device, dataset_name="Val")
df_test_w = extract_dataset_weights(test_loader, model, device, dataset_name="Test")

# 依次保存每个数据集的明细数据
df_train_w.to_csv("train_weights.csv", index=False, encoding="utf-8-sig")
df_val_w.to_csv("val_weights.csv", index=False, encoding="utf-8-sig")
df_test_w.to_csv("test_weights.csv", index=False, encoding="utf-8-sig")

# 合并总表用于对比分析
df_all = pd.concat([df_train_w, df_val_w, df_test_w], ignore_index=True)
df_all.to_csv("all_datasets_weights_summary.csv", index=False, encoding="utf-8-sig")

print("\n📁 所有权重数据已成功保存为:")
print("   - train_weights.csv")
print("   - val_weights.csv")
print("   - test_weights.csv")
print("   - all_datasets_weights_summary.csv")

# -------------------------------------------------------------------------
# 3. 统计指标分析（验证“一图一预测”与“泛化稳定性”）
# -------------------------------------------------------------------------
print("\n================ 📊 动态权重统计特性分析 ================")
summary_stats = df_all.groupby("dataset")[['spatial_weight', 'fft_weight']].agg(['mean', 'std', 'min', 'max'])
print(summary_stats)
print("==========================================================")

# -------------------------------------------------------------------------
# 4. 绘制并保存多数据集权重分布对比图
# -------------------------------------------------------------------------
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df_all, x="spatial_weight", hue="dataset", common_norm=False, fill=True, palette="muted", alpha=0.4)
plt.axvline(0.5, color='red', linestyle='--', label='Balanced Line (0.5)')
plt.title("Spatial Domain Weight Distribution Across Train, Val, and Test Sets", fontsize=12)
plt.xlabel("Spatial Weight (w_spatial)", fontsize=11)
plt.ylabel("Density", fontsize=11)
plt.legend(title="Dataset")
plt.savefig("weight_distribution_comparison.png", dpi=300, bbox_inches='tight')
plt.show()

print("📈 权重分布对比图已成功保存为: weight_distribution_comparison.png")


# In[14]:


import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. 核心模块定义
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()
    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x

class AdaptiveFusionNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        
        # RGB 分支
        rgb_backbone = resnet50(weights=None)
        self.rgb_features = nn.Sequential(
            rgb_backbone.conv1, rgb_backbone.bn1, rgb_backbone.relu, rgb_backbone.maxpool,
            rgb_backbone.layer1, rgb_backbone.layer2, rgb_backbone.layer3, rgb_backbone.layer4
        )
        self.rgb_cbam = CBAM(2048)
        self.rgb_pool = nn.AdaptiveAvgPool2d(1)
        
        # FFT 分支
        fft_backbone = resnet50(weights=None)
        self.fft_features = nn.Sequential(
            fft_backbone.conv1, fft_backbone.bn1, fft_backbone.relu, fft_backbone.maxpool,
            fft_backbone.layer1, fft_backbone.layer2, fft_backbone.layer3, fft_backbone.layer4
        )
        self.fft_cbam = CBAM(2048)
        self.fft_pool = nn.AdaptiveAvgPool2d(1)
        
        # 自适应融合门控
        self.fusion_gate = nn.Sequential(
            nn.Linear(2048 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )
        
        # 最终分类头
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, rgb_img, fft_img):
        rgb_feat = self.rgb_features(rgb_img)
        rgb_feat = self.rgb_cbam(rgb_feat)
        rgb_feat = self.rgb_pool(rgb_feat)
        rgb_feat = torch.flatten(rgb_feat, 1)

        fft_feat = self.fft_features(fft_img)
        fft_feat = self.fft_cbam(fft_feat)
        fft_feat = self.fft_pool(fft_feat)
        fft_feat = torch.flatten(fft_feat, 1)

        combined = torch.cat([rgb_feat, fft_feat], dim=1)
        weights = self.fusion_gate(combined)
        
        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]

        fused_feat = alpha * rgb_feat + beta * fft_feat
        out = self.classifier(fused_feat)
        
        return out, alpha, beta

# ==========================================
# 2. 数据集读取类
# ==========================================
class DetailedDualDomainDataset(Dataset):
    def __init__(self, rgb_root, fft_root, rgb_transform=None, fft_transform=None):
        self.rgb_transform = rgb_transform
        self.fft_transform = fft_transform
        self.samples = []
        img_suffixes = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")
        cls_mapping = {"fake": 0, "real": 1, "Fake": 0, "Real": 1}

        for cls_name in os.listdir(rgb_root):
            if cls_name.startswith(".") or cls_name not in cls_mapping:
                continue
            
            rgb_cls_dir = os.path.join(rgb_root, cls_name)
            fft_cls_name = "Fake" if cls_mapping[cls_name] == 0 else "Real"
            fft_cls_dir = os.path.join(fft_root, fft_cls_name)
            
            if not os.path.exists(fft_cls_dir):
                continue
                
            label = cls_mapping[cls_name]
            
            for fname in os.listdir(rgb_cls_dir):
                if fname.startswith(".") or not fname.endswith(img_suffixes):
                    continue
                
                rgb_path = os.path.join(rgb_cls_dir, fname)
                fft_path = os.path.join(fft_cls_dir, fname)
                
                if os.path.exists(fft_path):
                    category = "General"
                    fname_lower = fname.lower()
                    if "air" in fname_lower: category = "Air"
                    elif "water" in fname_lower: category = "Water"
                    elif "soil" in fname_lower: category = "Soil"
                    elif "solid" in fname_lower or "waste" in fname_lower: category = "Solid Waste"

                    self.samples.append({
                        "filename": fname,
                        "rgb_path": rgb_path,
                        "fft_path": fft_path,
                        "label": label,
                        "category": category
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        rgb_img = Image.open(item["rgb_path"]).convert("RGB")
        fft_img = Image.open(item["fft_path"]).convert("RGB")
        
        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)
        if self.fft_transform:
            fft_img = self.fft_transform(fft_img)
            
        return rgb_img, fft_img, item["label"], item["filename"], item["category"]

# ==========================================
# 3. 智能权重加载与三层分析主逻辑
# ==========================================
def extract_and_analyze(model_path, val_rgb_dir, val_fft_dir, device):
    rgb_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    fft_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = DetailedDualDomainDataset(val_rgb_dir, val_fft_dir, rgb_transform, fft_transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    model = AdaptiveFusionNet(num_classes=2).to(device)
    
    state_dict = torch.load(model_path, map_location=device)

    print("\n🔍 检查 .pth 权重文件中的 key:")
    gate_keys = [k for k in state_dict.keys() if "gate" in k or "fusion" in k]
    print(f"权重里关于 gate/fusion 的层名: {gate_keys}")

    # 如果键名存在对应不一致，自动尝试映射重命名
    new_state_dict = {}
    for k, v in state_dict.items():
        # 兼容处理可能存在的 key 命名偏差
        new_k = k
        new_state_dict[new_k] = v

    # 兼容模式加载
    incompatible = model.load_state_dict(new_state_dict, strict=False)
    
    if len(incompatible.missing_keys) > 0:
        print(f"⚠️ 提示: 以下 key 未完全对齐 (Missing): {incompatible.missing_keys}")
    else:
        print("✅ 权重 Perfect Match 成功匹配！")

    model.eval()

    records = []
    print("\n🔍 正在逐样本提取自适应权重 (α_RGB, β_FFT)...")
    with torch.no_grad():
        for rgb_imgs, fft_imgs, labels, filenames, categories in tqdm(loader):
            rgb_imgs, fft_imgs = rgb_imgs.to(device), fft_imgs.to(device)
            preds, alpha, beta = model(rgb_imgs, fft_imgs)
            
            pred_cls = torch.argmax(preds, dim=1).cpu().numpy()
            alphas = alpha.squeeze(1).cpu().numpy()
            betas = beta.squeeze(1).cpu().numpy()

            for fname, cat, label, pred, a, b in zip(filenames, categories, labels.numpy(), pred_cls, alphas, betas):
                records.append({
                    "filename": fname,
                    "category": cat,
                    "true_label": label,
                    "pred_label": pred,
                    "is_correct": bool(label == pred),
                    "alpha_rgb": float(a),
                    "beta_fft": float(b)
                })

    df = pd.DataFrame(records)
    csv_save_path = "权重sample_level_weights_analysis.csv"
    df.to_csv(csv_save_path, index=False)
    print(f"✅ 权重提取完成，数据已导出一览表至: {csv_save_path}")

    # ---------------- 第一层：整体权重分布统计 ----------------
    print("\n================ 第一层分析：整体 α/β 权重分布 ================")
    print(f"α (RGB)  -> Mean: {df['alpha_rgb'].mean():.4f} | Std: {df['alpha_rgb'].std():.4f} | Min: {df['alpha_rgb'].min():.4f} | Max: {df['alpha_rgb'].max():.4f}")
    print(f"β (FFT)  -> Mean: {df['beta_fft'].mean():.4f} | Std: {df['beta_fft'].std():.4f} | Min: {df['beta_fft'].min():.4f} | Max: {df['beta_fft'].max():.4f}")

    # ---------------- 第二层：分组统计分析 ----------------
    print("\n================ 第二层分析：真/伪样本权重对比 ================")
    label_stats = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].agg(["mean", "std", "count"])
    label_stats.index = ["Fake (0)", "Real (1)"]
    print(label_stats)

    # ---------------- 第三层：动态权重区间占比统计 ----------------
    print("\n================ 第三层分析：β_FFT 动态区间分布 ================")
    bins = [0.0, 0.25, 0.50, 0.75, 1.0]
    labels_interval = ["RGB-dominant (0-0.25)", "RGB-preferred (0.25-0.5)", "FFT-preferred (0.5-0.75)", "FFT-dominant (0.75-1.0)"]
    df["beta_range"] = pd.cut(df["beta_fft"], bins=bins, labels=labels_interval, include_lowest=True)
    
    interval_stats = df["beta_range"].value_counts().reindex(labels_interval)
    print(interval_stats)

    # ---------------- 图表自动生成 ----------------
    sns.set_theme(style="whitegrid", font="Arial")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.histplot(df["beta_fft"], bins=30, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Sample-level β_FFT Distribution", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("β_FFT Weight", fontsize=10)
    axes[0].set_ylabel("Sample Count", fontsize=10)

    label_df = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].mean().reset_index()
    label_df["true_label"] = label_df["true_label"].map({0: "Fake", 1: "Real"})
    label_df_melted = label_df.melt(id_vars="true_label", value_vars=["alpha_rgb", "beta_fft"], 
                                     var_name="Branch", value_name="Mean Weight")
    label_df_melted["Branch"] = label_df_melted["Branch"].map({"alpha_rgb": "α (RGB)", "beta_fft": "β (FFT)"})

    sns.barplot(data=label_df_melted, x="true_label", y="Mean Weight", hue="Branch", ax=axes[1], palette="Set2")
    axes[1].set_title("Mean Domain Weights by Label", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Class Label", fontsize=10)
    axes[1].set_ylabel("Mean Weight", fontsize=10)
    axes[1].set_ylim(0, 1.0)

    plt.tight_layout()
    plot_path = "adaptive_weights_analysis_fig.png"
    plt.savefig(plot_path, dpi=300)
    print(f"\n✅ 论文可视化图表已自动保存至: {plot_path}")

# ==========================================
# 4. 执行入口
# ==========================================
if __name__ == "__main__":
    MODEL_PATH = "best_best.pth"
    VAL_RGB_DIR = r"/Users/menghuan/Desktop/环境损害图像数据集最终/test"
    VAL_FFT_DIR = r"/Users/menghuan/Desktop/环境损害图像数据集最终/fft_test"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    extract_and_analyze(MODEL_PATH, VAL_RGB_DIR, VAL_FFT_DIR, DEVICE)


# In[27]:


import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. 核心模块定义
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()
    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x

class AdaptiveFusionNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        
        # RGB 分支
        rgb_backbone = resnet50(weights=None)
        self.rgb_features = nn.Sequential(
            rgb_backbone.conv1, rgb_backbone.bn1, rgb_backbone.relu, rgb_backbone.maxpool,
            rgb_backbone.layer1, rgb_backbone.layer2, rgb_backbone.layer3, rgb_backbone.layer4
        )
        self.rgb_cbam = CBAM(2048)
        self.rgb_pool = nn.AdaptiveAvgPool2d(1)
        
        # FFT 分支
        fft_backbone = resnet50(weights=None)
        self.fft_features = nn.Sequential(
            fft_backbone.conv1, fft_backbone.bn1, fft_backbone.relu, fft_backbone.maxpool,
            fft_backbone.layer1, fft_backbone.layer2, fft_backbone.layer3, fft_backbone.layer4
        )
        self.fft_cbam = CBAM(2048)
        self.fft_pool = nn.AdaptiveAvgPool2d(1)
        
        # 自适应融合门控
        self.fusion_gate = nn.Sequential(
            nn.Linear(2048 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )
        
        # 最终分类头
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, rgb_img, fft_img):
        rgb_feat = self.rgb_features(rgb_img)
        rgb_feat = self.rgb_cbam(rgb_feat)
        rgb_feat = self.rgb_pool(rgb_feat)
        rgb_feat = torch.flatten(rgb_feat, 1)

        fft_feat = self.fft_features(fft_img)
        fft_feat = self.fft_cbam(fft_feat)
        fft_feat = self.fft_pool(fft_feat)
        fft_feat = torch.flatten(fft_feat, 1)

        combined = torch.cat([rgb_feat, fft_feat], dim=1)
        weights = self.fusion_gate(combined)
        
        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]

        fused_feat = alpha * rgb_feat + beta * fft_feat
        out = self.classifier(fused_feat)
        
        return out, alpha, beta

# ==========================================
# 2. 数据集读取类
# ==========================================
class DetailedDualDomainDataset(Dataset):
    def __init__(self, rgb_root, fft_root, rgb_transform=None, fft_transform=None):
        self.rgb_transform = rgb_transform
        self.fft_transform = fft_transform
        self.samples = []
        img_suffixes = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")
        cls_mapping = {"fake": 0, "real": 1, "Fake": 0, "Real": 1}

        for cls_name in os.listdir(rgb_root):
            if cls_name.startswith(".") or cls_name not in cls_mapping:
                continue
            
            rgb_cls_dir = os.path.join(rgb_root, cls_name)
            fft_cls_name = "Fake" if cls_mapping[cls_name] == 0 else "Real"
            fft_cls_dir = os.path.join(fft_root, fft_cls_name)
            
            if not os.path.exists(fft_cls_dir):
                continue
                
            label = cls_mapping[cls_name]
            
            for fname in os.listdir(rgb_cls_dir):
                if fname.startswith(".") or not fname.endswith(img_suffixes):
                    continue
                
                rgb_path = os.path.join(rgb_cls_dir, fname)
                fft_path = os.path.join(fft_cls_dir, fname)
                
                if os.path.exists(fft_path):
                    category = "General"
                    fname_lower = fname.lower()
                    if "air" in fname_lower: category = "Air"
                    elif "water" in fname_lower: category = "Water"
                    elif "soil" in fname_lower: category = "Soil"
                    elif "solid" in fname_lower or "waste" in fname_lower: category = "Solid Waste"

                    self.samples.append({
                        "filename": fname,
                        "rgb_path": rgb_path,
                        "fft_path": fft_path,
                        "label": label,
                        "category": category
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        rgb_img = Image.open(item["rgb_path"]).convert("RGB")
        fft_img = Image.open(item["fft_path"]).convert("RGB")
        
        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)
        if self.fft_transform:
            fft_img = self.fft_transform(fft_img)
            
        return rgb_img, fft_img, item["label"], item["filename"], item["category"]

# ==========================================
# 3. 智能权重加载与三层分析主逻辑
# ==========================================
def extract_and_analyze(model_path, val_rgb_dir, val_fft_dir, device):
    rgb_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    fft_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = DetailedDualDomainDataset(val_rgb_dir, val_fft_dir, rgb_transform, fft_transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    model = AdaptiveFusionNet(num_classes=2).to(device)
    
    state_dict = torch.load(model_path, map_location=device)

    print("\n🔍 检查 .pth 权重文件中的 key:")
    gate_keys = [k for k in state_dict.keys() if "gate" in k or "fusion" in k]
    print(f"权重里关于 gate/fusion 的层名: {gate_keys}")

    # 如果键名存在对应不一致，自动尝试映射重命名
    new_state_dict = {}
    for k, v in state_dict.items():
        # 兼容处理可能存在的 key 命名偏差
        new_k = k
        new_state_dict[new_k] = v

    # 兼容模式加载
    incompatible = model.load_state_dict(new_state_dict, strict=False)
    
    if len(incompatible.missing_keys) > 0:
        print(f"⚠️ 提示: 以下 key 未完全对齐 (Missing): {incompatible.missing_keys}")
    else:
        print("✅ 权重 Perfect Match 成功匹配！")

    model.eval()

    records = []
    print("\n🔍 正在逐样本提取自适应权重 (α_RGB, β_FFT)...")
    with torch.no_grad():
        for rgb_imgs, fft_imgs, labels, filenames, categories in tqdm(loader):
            rgb_imgs, fft_imgs = rgb_imgs.to(device), fft_imgs.to(device)
            preds, alpha, beta = model(rgb_imgs, fft_imgs)
            
            pred_cls = torch.argmax(preds, dim=1).cpu().numpy()
            alphas = alpha.squeeze(1).cpu().numpy()
            betas = beta.squeeze(1).cpu().numpy()

            for fname, cat, label, pred, a, b in zip(filenames, categories, labels.numpy(), pred_cls, alphas, betas):
                records.append({
                    "filename": fname,
                    "category": cat,
                    "true_label": label,
                    "pred_label": pred,
                    "is_correct": bool(label == pred),
                    "alpha_rgb": float(a),
                    "beta_fft": float(b)
                })

    df = pd.DataFrame(records)
    csv_save_path = "权重sample_level_weights_analysis.csv"
    df.to_csv(csv_save_path, index=False)
    print(f"✅ 权重提取完成，数据已导出一览表至: {csv_save_path}")

    # ---------------- 第一层：整体权重分布统计 ----------------
    print("\n================ 第一层分析：整体 α/β 权重分布 ================")
    print(f"α (RGB)  -> Mean: {df['alpha_rgb'].mean():.4f} | Std: {df['alpha_rgb'].std():.4f} | Min: {df['alpha_rgb'].min():.4f} | Max: {df['alpha_rgb'].max():.4f}")
    print(f"β (FFT)  -> Mean: {df['beta_fft'].mean():.4f} | Std: {df['beta_fft'].std():.4f} | Min: {df['beta_fft'].min():.4f} | Max: {df['beta_fft'].max():.4f}")

    # ---------------- 第二层：分组统计分析 ----------------
    print("\n================ 第二层分析：真/伪样本权重对比 ================")
    label_stats = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].agg(["mean", "std", "count"])
    label_stats.index = ["Fake (0)", "Real (1)"]
    print(label_stats)

    # ---------------- 第三层：动态权重区间占比统计 ----------------
    print("\n================ 第三层分析：β_FFT 动态区间分布 ================")
    bins = [0.0, 0.25, 0.50, 0.75, 1.0]
    labels_interval = ["RGB-dominant (0-0.25)", "RGB-preferred (0.25-0.5)", "FFT-preferred (0.5-0.75)", "FFT-dominant (0.75-1.0)"]
    df["beta_range"] = pd.cut(df["beta_fft"], bins=bins, labels=labels_interval, include_lowest=True)
    
    interval_stats = df["beta_range"].value_counts().reindex(labels_interval)
    print(interval_stats)

    # ---------------- 图表自动生成 ----------------
    sns.set_theme(style="whitegrid", font="Arial")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.histplot(df["beta_fft"], bins=30, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Sample-level β_FFT Distribution", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("β_FFT Weight", fontsize=10)
    axes[0].set_ylabel("Sample Count", fontsize=10)

    label_df = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].mean().reset_index()
    label_df["true_label"] = label_df["true_label"].map({0: "Fake", 1: "Real"})
    label_df_melted = label_df.melt(id_vars="true_label", value_vars=["alpha_rgb", "beta_fft"], 
                                     var_name="Branch", value_name="Mean Weight")
    label_df_melted["Branch"] = label_df_melted["Branch"].map({"alpha_rgb": "α (RGB)", "beta_fft": "β (FFT)"})

    sns.barplot(data=label_df_melted, x="true_label", y="Mean Weight", hue="Branch", ax=axes[1], palette="Set2")
    axes[1].set_title("Mean Domain Weights by Label", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Class Label", fontsize=10)
    axes[1].set_ylabel("Mean Weight", fontsize=10)
    axes[1].set_ylim(0, 1.0)

    plt.tight_layout()
    plot_path = "adaptive_weights_analysis_fig.png"
    plt.savefig(plot_path, dpi=300)
    print(f"\n✅ 论文可视化图表已自动保存至: {plot_path}")

# ==========================================
# 4. 执行入口
# ==========================================
if __name__ == "__main__":
    MODEL_PATH = "best_best.pth"
    VAL_RGB_DIR = r"/Users/menghuan/Desktop/10.25环境损害图像数据集/test"
    VAL_FFT_DIR = r"/Users/menghuan/Desktop/10.25环境损害图像数据集/test_fft"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    extract_and_analyze(MODEL_PATH, VAL_RGB_DIR, VAL_FFT_DIR, DEVICE)


# In[ ]:





# In[ ]:





# In[16]:


import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. 核心网络模型定义
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()
    def forward(self, x):
        return self.sa(self.ca(x) * x) * x

class AdaptiveFusionNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        
        rgb_backbone = resnet50(weights=None)
        self.rgb_features = nn.Sequential(
            rgb_backbone.conv1, rgb_backbone.bn1, rgb_backbone.relu, rgb_backbone.maxpool,
            rgb_backbone.layer1, rgb_backbone.layer2, rgb_backbone.layer3, rgb_backbone.layer4
        )
        self.rgb_cbam = CBAM(2048)
        self.rgb_pool = nn.AdaptiveAvgPool2d(1)
        
        fft_backbone = resnet50(weights=None)
        self.fft_features = nn.Sequential(
            fft_backbone.conv1, fft_backbone.bn1, fft_backbone.relu, fft_backbone.maxpool,
            fft_backbone.layer1, fft_backbone.layer2, fft_backbone.layer3, fft_backbone.layer4
        )
        self.fft_cbam = CBAM(2048)
        self.fft_pool = nn.AdaptiveAvgPool2d(1)
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(2048 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, rgb_img, fft_img):
        rgb_feat = torch.flatten(self.rgb_pool(self.rgb_cbam(self.rgb_features(rgb_img))), 1)
        fft_feat = torch.flatten(self.fft_pool(self.fft_cbam(self.fft_features(fft_img))), 1)

        combined = torch.cat([rgb_feat, fft_feat], dim=1)
        weights = self.fusion_gate(combined)
        
        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]

        fused_feat = alpha * rgb_feat + beta * fft_feat
        out = self.classifier(fused_feat)
        
        return out, alpha, beta

# ==========================================
# 2. 支持全量集标注的数据集类
# ==========================================
class FullDualDomainDataset(Dataset):
    def __init__(self, split_name, rgb_root, fft_root, rgb_transform=None, fft_transform=None):
        self.split_name = split_name
        self.rgb_transform = rgb_transform
        self.fft_transform = fft_transform
        self.samples = []
        img_suffixes = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")
        cls_mapping = {"fake": 0, "real": 1, "Fake": 0, "Real": 1}

        for cls_name in os.listdir(rgb_root):
            if cls_name.startswith(".") or cls_name not in cls_mapping:
                continue
            
            rgb_cls_dir = os.path.join(rgb_root, cls_name)
            fft_cls_name = "Fake" if cls_mapping[cls_name] == 0 else "Real"
            fft_cls_dir = os.path.join(fft_root, fft_cls_name)
            
            if not os.path.exists(fft_cls_dir):
                continue
                
            label = cls_mapping[cls_name]
            
            for fname in os.listdir(rgb_cls_dir):
                if fname.startswith(".") or not fname.endswith(img_suffixes):
                    continue
                
                rgb_path = os.path.join(rgb_cls_dir, fname)
                fft_path = os.path.join(fft_cls_dir, fname)
                
                if os.path.exists(fft_path):
                    # 从文件名识别场景，默认为 General
                    category = "General"
                    fname_lower = fname.lower()
                    if "air" in fname_lower: category = "Air"
                    elif "water" in fname_lower: category = "Water"
                    elif "soil" in fname_lower: category = "Soil"
                    elif "solid" in fname_lower or "waste" in fname_lower: category = "Solid Waste"

                    self.samples.append({
                        "split": split_name,
                        "filename": fname,
                        "rgb_path": rgb_path,
                        "fft_path": fft_path,
                        "label": label,
                        "category": category
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        rgb_img = Image.open(item["rgb_path"]).convert("RGB")
        fft_img = Image.open(item["fft_path"]).convert("RGB")
        
        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)
        if self.fft_transform:
            fft_img = self.fft_transform(fft_img)
            
        return rgb_img, fft_img, item["label"], item["filename"], item["category"], item["split"]

# ==========================================
# 3. 全量数据提取与机制分析
# ==========================================
def extract_all_and_analyze(model_path, datasets_dict, device):
    rgb_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    fft_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    all_records = []

    model = AdaptiveFusionNet(num_classes=2).to(device)
    state_dict = torch.load(model_path, map_location=device)

    # 兼容模式加载权重
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    print("\n🚀 开始对 Train / Val / Test 全量数据集提取自适应权重...")

    for split_name, (rgb_dir, fft_dir) in datasets_dict.items():
        if not os.path.exists(rgb_dir) or not os.path.exists(fft_dir):
            print(f"⚠️ 路径不存在，跳过: {split_name}")
            continue

        dataset = FullDualDomainDataset(split_name, rgb_dir, fft_dir, rgb_transform, fft_transform)
        loader = DataLoader(dataset, batch_size=16, shuffle=False)
        print(f"\n📂 处理数据集分支 [{split_name}] - 样本量: {len(dataset)}")

        with torch.no_grad():
            for rgb_imgs, fft_imgs, labels, filenames, categories, splits in tqdm(loader):
                rgb_imgs, fft_imgs = rgb_imgs.to(device), fft_imgs.to(device)
                preds, alpha, beta = model(rgb_imgs, fft_imgs)
                
                pred_cls = torch.argmax(preds, dim=1).cpu().numpy()
                alphas = alpha.squeeze(1).cpu().numpy()
                betas = beta.squeeze(1).cpu().numpy()

                for fname, cat, label, pred, a, b, sp in zip(filenames, categories, labels.numpy(), pred_cls, alphas, betas, splits):
                    all_records.append({
                        "split": sp,
                        "filename": fname,
                        "category": cat,
                        "true_label": label,
                        "pred_label": pred,
                        "is_correct": bool(label == pred),
                        "alpha_rgb": float(a),
                        "beta_fft": float(b)
                    })

    df = pd.DataFrame(all_records)
    csv_save_path = "full权重占比分析2_dataset_sample_weights.csv"
    df.to_csv(csv_save_path, index=False)
    print(f"\n✅ 全量数据集样本权重提取完成！数据表已导出至: {csv_save_path} (共 {len(df)} 条记录)")

    # ---------------- 统计分析 ----------------
    print("\n================ 1. 各数据集 (Train/Val/Test) 权重对比 ================")
    split_stats = df.groupby("split")[["alpha_rgb", "beta_fft"]].agg(["mean", "std", "count"])
    print(split_stats)

    print("\n================ 2. 全量数据在不同分类 (Fake vs Real) 下的权重 ================")
    label_stats = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].agg(["mean", "std"])
    label_stats.index = ["Fake (0)", "Real (1)"]
    print(label_stats)

    print("\n================ 3. 全量数据在 β_FFT 动态区间分布 ================")
    bins = [0.0, 0.25, 0.50, 0.75, 1.0]
    labels_interval = ["RGB-dominant (0-0.25)", "RGB-preferred (0.25-0.5)", "FFT-preferred (0.5-0.75)", "FFT-dominant (0.75-1.0)"]
    df["beta_range"] = pd.cut(df["beta_fft"], bins=bins, labels=labels_interval, include_lowest=True)
    print(df["beta_range"].value_counts().reindex(labels_interval))

    # ---------------- 多维论文对比图生成 ----------------
    sns.set_theme(style="whitegrid", font="Arial")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 图 1: 全量 β_FFT 样本级分布直方图
    sns.histplot(df["beta_fft"], bins=30, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Overall β_FFT Distribution (All Splits)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("β_FFT Weight", fontsize=10)
    axes[0].set_ylabel("Sample Count", fontsize=10)

    # 图 2: 不同 Split (Train/Val/Test) 下的权重对比
    split_df = df.groupby("split")[["alpha_rgb", "beta_fft"]].mean().reset_index()
    split_df_melted = split_df.melt(id_vars="split", value_vars=["alpha_rgb", "beta_fft"], var_name="Branch", value_name="Mean Weight")
    split_df_melted["Branch"] = split_df_melted["Branch"].map({"alpha_rgb": "α (RGB)", "beta_fft": "β (FFT)"})
    sns.barplot(data=split_df_melted, x="split", y="Mean Weight", hue="Branch", ax=axes[1], palette="Set2")
    axes[1].set_title("Mean Weights across Data Splits", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Data Split", fontsize=10)
    axes[1].set_ylim(0, 1.0)

    # 图 3: 真 / 伪 (Fake / Real) 样本的权重分配差异
    label_df = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].mean().reset_index()
    label_df["true_label"] = label_df["true_label"].map({0: "Fake", 1: "Real"})
    label_df_melted = label_df.melt(id_vars="true_label", value_vars=["alpha_rgb", "beta_fft"], var_name="Branch", value_name="Mean Weight")
    label_df_melted["Branch"] = label_df_melted["Branch"].map({"alpha_rgb": "α (RGB)", "beta_fft": "β (FFT)"})
    sns.barplot(data=label_df_melted, x="true_label", y="Mean Weight", hue="Branch", ax=axes[2], palette="Pastel1")
    axes[2].set_title("Mean Weights for Real vs Fake", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Class Label", fontsize=10)
    axes[2].set_ylim(0, 1.0)

    plt.tight_layout()
    plot_path = "权重占比分析2full_dataset_adaptive_weights_analysis.png"
    plt.savefig(plot_path, dpi=300)
    print(f"\n✅ 全量数据集论文对比插图已保存至: {plot_path}")

# ==========================================
# 4. 执行入口 (整合你的 6 个完整路径)
# ==========================================
if __name__ == "__main__":
    MODEL_PATH = "best_best.pth"

    # 包含你的全部 6 个数据文件夹路径
    DATASETS = {
        "Train": (
            r"/Users/menghuan/Desktop/10.25环境损害图像数据集/train",
            r"/Users/menghuan/Desktop/10.25环境损害图像数据集/train_fft"
        ),
        "Val": (
            r"/Users/menghuan/Desktop/10.25环境损害图像数据集/val",
            r"/Users/menghuan/Desktop/10.25环境损害图像数据集/val_fft"
        ),
        "Test": (
            r"/Users/menghuan/Desktop/10.25环境损害图像数据集/test",
            r"/Users/menghuan/Desktop/10.25环境损害图像数据集/test_fft"
        )
    }

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_all_and_analyze(MODEL_PATH, DATASETS, DEVICE)


# In[18]:


import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. 核心网络模型定义
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()
    def forward(self, x):
        return self.sa(self.ca(x) * x) * x

class AdaptiveFusionNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        
        rgb_backbone = resnet50(weights=None)
        self.rgb_features = nn.Sequential(
            rgb_backbone.conv1, rgb_backbone.bn1, rgb_backbone.relu, rgb_backbone.maxpool,
            rgb_backbone.layer1, rgb_backbone.layer2, rgb_backbone.layer3, rgb_backbone.layer4
        )
        self.rgb_cbam = CBAM(2048)
        self.rgb_pool = nn.AdaptiveAvgPool2d(1)
        
        fft_backbone = resnet50(weights=None)
        self.fft_features = nn.Sequential(
            fft_backbone.conv1, fft_backbone.bn1, fft_backbone.relu, fft_backbone.maxpool,
            fft_backbone.layer1, fft_backbone.layer2, fft_backbone.layer3, fft_backbone.layer4
        )
        self.fft_cbam = CBAM(2048)
        self.fft_pool = nn.AdaptiveAvgPool2d(1)
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(2048 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, rgb_img, fft_img):
        rgb_feat = torch.flatten(self.rgb_pool(self.rgb_cbam(self.rgb_features(rgb_img))), 1)
        fft_feat = torch.flatten(self.fft_pool(self.fft_cbam(self.fft_features(fft_img))), 1)

        combined = torch.cat([rgb_feat, fft_feat], dim=1)
        weights = self.fusion_gate(combined)
        
        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]

        fused_feat = alpha * rgb_feat + beta * fft_feat
        out = self.classifier(fused_feat)
        
        return out, alpha, beta

# ==========================================
# 2. 支持全量集标注的数据集类
# ==========================================
class FullDualDomainDataset(Dataset):
    def __init__(self, split_name, rgb_root, fft_root, rgb_transform=None, fft_transform=None):
        self.split_name = split_name
        self.rgb_transform = rgb_transform
        self.fft_transform = fft_transform
        self.samples = []
        img_suffixes = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")
        cls_mapping = {"fake": 0, "real": 1, "Fake": 0, "Real": 1}

        for cls_name in os.listdir(rgb_root):
            if cls_name.startswith(".") or cls_name not in cls_mapping:
                continue
            
            rgb_cls_dir = os.path.join(rgb_root, cls_name)
            fft_cls_name = "Fake" if cls_mapping[cls_name] == 0 else "Real"
            fft_cls_dir = os.path.join(fft_root, fft_cls_name)
            
            if not os.path.exists(fft_cls_dir):
                continue
                
            label = cls_mapping[cls_name]
            
            for fname in os.listdir(rgb_cls_dir):
                if fname.startswith(".") or not fname.endswith(img_suffixes):
                    continue
                
                rgb_path = os.path.join(rgb_cls_dir, fname)
                fft_path = os.path.join(fft_cls_dir, fname)
                
                if os.path.exists(fft_path):
                    # 从文件名识别场景，默认为 General
                    category = "General"
                    fname_lower = fname.lower()
                    if "air" in fname_lower: category = "Air"
                    elif "water" in fname_lower: category = "Water"
                    elif "soil" in fname_lower: category = "Soil"
                    elif "solid" in fname_lower or "waste" in fname_lower: category = "Solid Waste"

                    self.samples.append({
                        "split": split_name,
                        "filename": fname,
                        "rgb_path": rgb_path,
                        "fft_path": fft_path,
                        "label": label,
                        "category": category
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        rgb_img = Image.open(item["rgb_path"]).convert("RGB")
        fft_img = Image.open(item["fft_path"]).convert("RGB")
        
        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)
        if self.fft_transform:
            fft_img = self.fft_transform(fft_img)
            
        return rgb_img, fft_img, item["label"], item["filename"], item["category"], item["split"]

# ==========================================
# 3. 全量数据提取与机制分析
# ==========================================
def extract_all_and_analyze(model_path, datasets_dict, device):
    rgb_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    fft_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    all_records = []

    model = AdaptiveFusionNet(num_classes=2).to(device)
    state_dict = torch.load(model_path, map_location=device)

    # 兼容模式加载权重
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    print("\n🚀 开始对 Train / Val / Test 全量数据集提取自适应权重...")

    for split_name, (rgb_dir, fft_dir) in datasets_dict.items():
        if not os.path.exists(rgb_dir) or not os.path.exists(fft_dir):
            print(f"⚠️ 路径不存在，跳过: {split_name}")
            continue

        dataset = FullDualDomainDataset(split_name, rgb_dir, fft_dir, rgb_transform, fft_transform)
        loader = DataLoader(dataset, batch_size=16, shuffle=False)
        print(f"\n📂 处理数据集分支 [{split_name}] - 样本量: {len(dataset)}")

        with torch.no_grad():
            for rgb_imgs, fft_imgs, labels, filenames, categories, splits in tqdm(loader):
                rgb_imgs, fft_imgs = rgb_imgs.to(device), fft_imgs.to(device)
                preds, alpha, beta = model(rgb_imgs, fft_imgs)
                
                pred_cls = torch.argmax(preds, dim=1).cpu().numpy()
                alphas = alpha.squeeze(1).cpu().numpy()
                betas = beta.squeeze(1).cpu().numpy()

                for fname, cat, label, pred, a, b, sp in zip(filenames, categories, labels.numpy(), pred_cls, alphas, betas, splits):
                    all_records.append({
                        "split": sp,
                        "filename": fname,
                        "category": cat,
                        "true_label": label,
                        "pred_label": pred,
                        "is_correct": bool(label == pred),
                        "alpha_rgb": float(a),
                        "beta_fft": float(b)
                    })

    df = pd.DataFrame(all_records)
    csv_save_path = "full_dataset_sample_weights.csv"
    df.to_csv(csv_save_path, index=False)
    print(f"\n✅ 全量数据集样本权重提取完成！数据表已导出至: {csv_save_path} (共 {len(df)} 条记录)")

    # ---------------- 统计分析 ----------------
    print("\n================ 1. 各数据集 (Train/Val/Test) 权重对比 ================")
    split_stats = df.groupby("split")[["alpha_rgb", "beta_fft"]].agg(["mean", "std", "count"])
    print(split_stats)

    print("\n================ 2. 全量数据在不同分类 (Fake vs Real) 下的权重 ================")
    label_stats = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].agg(["mean", "std"])
    label_stats.index = ["Fake (0)", "Real (1)"]
    print(label_stats)

    print("\n================ 3. 全量数据在 β_FFT 动态区间分布 ================")
    bins = [0.0, 0.25, 0.50, 0.75, 1.0]
    labels_interval = ["RGB-dominant (0-0.25)", "RGB-preferred (0.25-0.5)", "FFT-preferred (0.5-0.75)", "FFT-dominant (0.75-1.0)"]
    df["beta_range"] = pd.cut(df["beta_fft"], bins=bins, labels=labels_interval, include_lowest=True)
    print(df["beta_range"].value_counts().reindex(labels_interval))

    # ---------------- 多维论文对比图生成 ----------------
    sns.set_theme(style="whitegrid", font="Arial")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 图 1: 全量 β_FFT 样本级分布直方图
    sns.histplot(df["beta_fft"], bins=30, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Overall β_FFT Distribution (All Splits)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("β_FFT Weight", fontsize=10)
    axes[0].set_ylabel("Sample Count", fontsize=10)

    # 图 2: 不同 Split (Train/Val/Test) 下的权重对比
    split_df = df.groupby("split")[["alpha_rgb", "beta_fft"]].mean().reset_index()
    split_df_melted = split_df.melt(id_vars="split", value_vars=["alpha_rgb", "beta_fft"], var_name="Branch", value_name="Mean Weight")
    split_df_melted["Branch"] = split_df_melted["Branch"].map({"alpha_rgb": "α (RGB)", "beta_fft": "β (FFT)"})
    sns.barplot(data=split_df_melted, x="split", y="Mean Weight", hue="Branch", ax=axes[1], palette="Set2")
    axes[1].set_title("Mean Weights across Data Splits", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Data Split", fontsize=10)
    axes[1].set_ylim(0, 1.0)

    # 图 3: 真 / 伪 (Fake / Real) 样本的权重分配差异
    label_df = df.groupby("true_label")[["alpha_rgb", "beta_fft"]].mean().reset_index()
    label_df["true_label"] = label_df["true_label"].map({0: "Fake", 1: "Real"})
    label_df_melted = label_df.melt(id_vars="true_label", value_vars=["alpha_rgb", "beta_fft"], var_name="Branch", value_name="Mean Weight")
    label_df_melted["Branch"] = label_df_melted["Branch"].map({"alpha_rgb": "α (RGB)", "beta_fft": "β (FFT)"})
    sns.barplot(data=label_df_melted, x="true_label", y="Mean Weight", hue="Branch", ax=axes[2], palette="Pastel1")
    axes[2].set_title("Mean Weights for Real vs Fake", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Class Label", fontsize=10)
    axes[2].set_ylim(0, 1.0)

    plt.tight_layout()
    plot_path = "full_dataset_adaptive_weights_analysis.png"
    plt.savefig(plot_path, dpi=300)
    print(f"\n✅ 全量数据集论文对比插图已保存至: {plot_path}")

# ==========================================
# 4. 执行入口 (整合你的 6 个完整路径)
# ==========================================
if __name__ == "__main__":
    MODEL_PATH = "/Users/menghuan/Desktop/Adaptive_Fusion_Best.pth的副本"

    # 包含你的全部 6 个数据文件夹路径
    DATASETS = {
        "Train": (
            r"/Users/menghuan/Desktop/环境损害图像数据集最终/train",
            r"/Users/menghuan/Desktop/环境损害图像数据集最终/fft_train"
        ),
        "Val": (
            r"/Users/menghuan/Desktop/环境损害图像数据集最终/val",
            r"/Users/menghuan/Desktop/环境损害图像数据集最终/fft_val"
        ),
        "Test": (
            r"/Users/menghuan/Desktop/环境损害图像数据集最终/test",
            r"/Users/menghuan/Desktop/环境损害图像数据集最终/fft_test"
        )
    }

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_all_and_analyze(MODEL_PATH, DATASETS, DEVICE)


# In[11]:


import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------------
# 0. 模型定义（需要与训练时的模型结构完全一致）
# -------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return (x * self.ca(x)) * self.sa(x * self.ca(x))

class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )

    def forward(self, x):
        return self.features(x)

class DualDomainCBAMNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.spatial_backbone = ResNet50Backbone(pretrained=pretrained)
        self.fft_backbone = ResNet50Backbone(pretrained=pretrained)
        self.spatial_cbam = CBAM(in_planes=2048)
        self.fft_cbam = CBAM(in_planes=2048)

    def forward(self, spatial_img, fft_img):
        return self.spatial_cbam(self.spatial_backbone(spatial_img)), \
               self.fft_cbam(self.fft_backbone(fft_img))

class DynamicBalancedFusion(nn.Module):
    def __init__(self, channels=2048):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gating_fc = nn.Sequential(
            nn.Linear(channels * 2, channels // 8),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 8, 2)
        )
        nn.init.constant_(self.gating_fc[-1].bias, 0.0)

    def forward(self, spatial_feat, fft_feat):
        b, c, h, w = spatial_feat.shape
        combined = torch.cat([self.pool(spatial_feat).view(b, c), self.pool(fft_feat).view(b, c)], dim=1)
        weights = torch.softmax(self.gating_fc(combined), dim=1)
        
        w_spatial = weights[:, 0].view(b, 1, 1, 1)
        w_fft = weights[:, 1].view(b, 1, 1, 1)
        
        fused_feat = w_spatial * spatial_feat + w_fft * fft_feat
        return fused_feat, w_spatial.mean().item(), w_fft.mean().item()

class EnvironmentalTamperNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.backbone = DualDomainCBAMNet(pretrained=pretrained)
        self.fusion = DynamicBalancedFusion(channels=2048)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, spatial_img, fft_img):
        spatial_feat, fft_feat = self.backbone(spatial_img, fft_img)
        fused_feat, w_s, w_f = self.fusion(spatial_feat, fft_feat)
        out = self.classifier(self.global_pool(fused_feat))
        return out, w_s, w_f

# -------------------------------------------------------------------------
# 1. 自动生成测试集 FFT 频域图（如果还没有的话）
# -------------------------------------------------------------------------
test_spatial_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/盲样"  # 请确保您的测试集路径正确
test_fft_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/盲样_fft"

def generate_test_fft_if_needed(input_root, output_root):
    input_path = Path(input_root)
    output_path = Path(output_root)
    
    if output_path.exists() and any(output_path.iterdir()):
        print(f"检测到测试集频域目录已存在: {output_root}，跳过重复生成。")
        return

    print(f"正在自动生成测试集频域图到: {output_root} ...")
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_files = [p for p in input_path.glob("**/*") if p.suffix.lower() in valid_extensions]

    for img_path in tqdm(image_files, desc="生成测试集 FFT"):
        rel_path = img_path.relative_to(input_path)
        out_img_path = output_path / rel_path
        out_img_path.parent.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_float = np.float32(img)
        fft_shifted = np.fft.fftshift(np.fft.fft2(img_float))
        magnitude_spectrum = np.log1p(np.abs(fft_shifted))
        magnitude_spectrum = cv2.normalize(magnitude_spectrum, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        cv2.imwrite(str(out_img_path), np.uint8(magnitude_spectrum))
    print("测试集 FFT 频域图生成完毕！")

# 检查并生成测试集 FFT
if Path(test_spatial_dir).exists():
    generate_test_fft_if_needed(test_spatial_dir, test_fft_dir)
else:
    print(f"[提示] 请确认您的测试集路径是否正确: {test_spatial_dir}")


# -------------------------------------------------------------------------
# 2. 测试集 Dataset 定义（记录文件路径方便导出明细）
# -------------------------------------------------------------------------
class TestDualDomainDataset(Dataset):
    def __init__(self, spatial_dir, fft_dir, transform=None):
        self.spatial_dir = Path(spatial_dir)
        self.fft_dir = Path(fft_dir)
        self.transform = transform
        self.valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.samples = []
        self.class_to_idx = {}

        subdirs = sorted([d for d in self.spatial_dir.iterdir() if d.is_dir()])
        for idx, subdir in enumerate(subdirs):
            self.class_to_idx[subdir.name] = idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        for class_name, class_idx in self.class_to_idx.items():
            s_class_path = self.spatial_dir / class_name
            f_class_path = self.fft_dir / class_name
            for img_path in s_class_path.glob('*'):
                if img_path.suffix.lower() in self.valid_exts:
                    rel_path = img_path.relative_to(s_class_path)
                    fft_path = f_class_path / rel_path
                    if fft_path.exists():
                        self.samples.append((str(img_path), str(fft_path), class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s_path, f_path, label = self.samples[idx]
        s_img = Image.open(s_path).convert('RGB')
        f_img = Image.open(f_path).convert('RGB')

        if self.transform:
            s_img = self.transform(s_img)
            f_img = self.transform(f_img)

        return s_img, f_img, label, s_path


# -------------------------------------------------------------------------
# 3. 加载模型并在测试集上进行评估推理
# -------------------------------------------------------------------------
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

device = torch.device("cpu") # 延续您的 CPU 环境
test_dataset = TestDualDomainDataset(test_spatial_dir, test_fft_dir, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)

# 实例化模型结构并加载 best_best.pth
model = EnvironmentalTamperNet(num_classes=2, pretrained=False).to(device)
model.load_state_dict(torch.load("best_best.pth", map_location=device))
model.eval()

y_true = []
y_pred = []
y_probs = []
sample_records = []

print("正在测试集上进行推理评估...")
with torch.no_grad():
    for spatial_imgs, fft_imgs, labels, paths in tqdm(test_loader, desc="测试推理"):
        spatial_imgs = spatial_imgs.to(device)
        fft_imgs = fft_imgs.to(device)
        
        outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)
        
        y_true.extend(labels.numpy())
        y_pred.extend(preds.cpu().numpy())
        y_probs.extend(probs.cpu().numpy())
        
        for i in range(len(paths)):
            sample_records.append({
                "image_path": paths[i],
                "true_label": test_dataset.idx_to_class[labels[i].item()],
                "pred_label": test_dataset.idx_to_class[preds[i].item()],
                "confidence": probs[i][preds[i]].item(),
                "spatial_weight": w_s,
                "fft_weight": w_f
            })

# -------------------------------------------------------------------------
# 4. 计算各项核心指标与生成“数据test”
# -------------------------------------------------------------------------
accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')

print("\n================ 🏆 测试集评估结果报告 ================")
print(f"准确率 (Accuracy):  {accuracy * 100:.2f}%")
print(f"精确率 (Precision): {precision:.4f}")
print(f"召回率 (Recall):    {recall:.4f}")
print(f"F1 分数 (F1-Score): {f1:.4f}")
print("======================================================")

print("\n详细分类报告 (Classification Report):")
print(classification_report(y_true, y_pred, target_names=list(test_dataset.class_to_idx.keys())))

# 保存每个样本的详细预测数据到“数据test.csv”
df_test = pd.DataFrame(sample_records)
df_test.to_csv("数据test.csv", index=False, encoding="utf-8-sig")
print("\n📁 每个样本的详细数据已成功保存至: 数据test.csv")

# -------------------------------------------------------------------------
# 5. 保存混淆矩阵图（不弹出显示窗口）
# -------------------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=list(test_dataset.class_to_idx.keys()),
            yticklabels=list(test_dataset.class_to_idx.keys()))
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix - Test Set')
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()  # 关闭画布，防止弹窗并释放内存
print("📊 混淆矩阵图已成功保存为: confusion_matrix.png")


# In[5]:


import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体（确保图表中能正常显示中文标签/标题）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Songti SC', 'STHeiti', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------------------------------------------------------
# 0. 模型定义（保持与训练逻辑一致）
# -------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return (x * self.ca(x)) * self.sa(x * self.ca(x))

class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        resnet = models.resnet50(weights=None)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )

    def forward(self, x):
        return self.features(x)

class DualDomainCBAMNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.spatial_backbone = ResNet50Backbone(pretrained=pretrained)
        self.fft_backbone = ResNet50Backbone(pretrained=pretrained)
        self.spatial_cbam = CBAM(in_planes=2048)
        self.fft_cbam = CBAM(in_planes=2048)

    def forward(self, spatial_img, fft_img):
        return self.spatial_cbam(self.spatial_backbone(spatial_img)), \
               self.fft_cbam(self.fft_backbone(fft_img))

class DynamicBalancedFusion(nn.Module):
    def __init__(self, channels=2048):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gating_fc = nn.Sequential(
            nn.Linear(channels * 2, channels // 8),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 8, 2)
        )

    def forward(self, spatial_feat, fft_feat):
        b, c, h, w = spatial_feat.shape
        combined = torch.cat([self.pool(spatial_feat).view(b, c), self.pool(fft_feat).view(b, c)], dim=1)
        weights = torch.softmax(self.gating_fc(combined), dim=1)
        
        w_spatial = weights[:, 0].view(b, 1, 1, 1)
        w_fft = weights[:, 1].view(b, 1, 1, 1)
        
        fused_feat = w_spatial * spatial_feat + w_fft * fft_feat
        return fused_feat, w_spatial.mean().item(), w_fft.mean().item()

class EnvironmentalTamperNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        self.backbone = DualDomainCBAMNet(pretrained=pretrained)
        self.fusion = DynamicBalancedFusion(channels=2048)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, spatial_img, fft_img):
        spatial_feat, fft_feat = self.backbone(spatial_img, fft_img)
        fused_feat, w_s, w_f = self.fusion(spatial_feat, fft_feat)
        out = self.classifier(self.global_pool(fused_feat))
        return out, w_s, w_f


# -------------------------------------------------------------------------
# 1. Dataset 定义（同时记录频域图像路径以供拼接显示）
# -------------------------------------------------------------------------
class TestDualDomainDataset(Dataset):
    def __init__(self, spatial_dir, fft_dir, transform=None):
        self.spatial_dir = Path(spatial_dir)
        self.fft_dir = Path(fft_dir)
        self.transform = transform
        self.valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.samples = []
        self.class_to_idx = {}

        subdirs = sorted([d for d in self.spatial_dir.iterdir() if d.is_dir()])
        for idx, subdir in enumerate(subdirs):
            self.class_to_idx[subdir.name] = idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        for class_name, class_idx in self.class_to_idx.items():
            s_class_path = self.spatial_dir / class_name
            f_class_path = self.fft_dir / class_name
            for img_path in s_class_path.glob('*'):
                if img_path.suffix.lower() in self.valid_exts:
                    rel_path = img_path.relative_to(s_class_path)
                    fft_path = f_class_path / rel_path
                    if fft_path.exists():
                        self.samples.append((str(img_path), str(fft_path), class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s_path, f_path, label = self.samples[idx]
        s_img = Image.open(s_path).convert('RGB')
        f_img = Image.open(f_path).convert('RGB')

        if self.transform:
            s_img_t = self.transform(s_img)
            f_img_t = self.transform(f_img)

        return s_img_t, f_img_t, label, s_path, f_path


# -------------------------------------------------------------------------
# 2. 识别错误样本提取与可视化脚本主体
# -------------------------------------------------------------------------
def run_error_analysis():
    test_spatial_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/盲样"
    test_fft_dir = "/Users/menghuan/Desktop/10.25环境损害图像数据集/盲样_fft"
    output_error_dir = Path("error_analysis_results")
    output_error_dir.mkdir(exist_ok=True)

    device = torch.device("cpu")
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = TestDualDomainDataset(test_spatial_dir, test_fft_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)

    # 加载已训练好的模型
    model = EnvironmentalTamperNet(num_classes=2, pretrained=False).to(device)
    model.load_state_dict(torch.load("best_best.pth", map_location=device))
    model.eval()

    error_records = []

    print("正在测试集上寻找识别错误的样本...")
    with torch.no_grad():
        for spatial_imgs, fft_imgs, labels, s_paths, f_paths in tqdm(test_loader, desc="错误筛选推理"):
            spatial_imgs = spatial_imgs.to(device)
            fft_imgs = fft_imgs.to(device)

            outputs, w_s, w_f = model(spatial_imgs, fft_imgs)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            for i in range(len(labels)):
                true_idx = labels[i].item()
                pred_idx = preds[i].item()

                # 判断是否发生识别错误
                if true_idx != pred_idx:
                    true_class = test_dataset.idx_to_class[true_idx]
                    pred_class = test_dataset.idx_to_class[pred_idx]
                    conf = probs[i][pred_idx].item()
                    true_conf = probs[i][true_idx].item()

                    error_records.append({
                        "spatial_image_path": s_paths[i],
                        "fft_image_path": f_paths[i],
                        "true_label": true_class,
                        "pred_label": pred_class,
                        "wrong_confidence": round(conf, 4),
                        "true_label_confidence": round(true_conf, 4),
                        "spatial_weight": round(w_s, 4),
                        "fft_weight": round(w_f, 4)
                    })

    # 1. 导出识别错误的详细 CSV 列表
    df_errors = pd.DataFrame(error_records)
    error_csv_path = output_error_dir / "error_samples.csv"
    df_errors.to_csv(error_csv_path, index=False, encoding="utf-8-sig")
    
    print(f"\n[结果汇总] 共发现 {len(df_errors)} 个误判样本。")
    print(f"📁 错误样本明细已保存至: {error_csv_path}")

    if len(df_errors) == 0:
        print("未发现任何误判样本，分类模型表现完美！")
        return

    # 2. 生成识别错误样本的直观对比拼图（空域图 vs 频域图）
    print("正在保存误判样本对比画板...")
    images_per_page = 6
    num_errors = len(error_records)
    
    for start_idx in range(0, num_errors, images_per_page):
        batch_errors = error_records[start_idx : start_idx + images_per_page]
        fig, axes = plt.subplots(len(batch_errors), 2, figsize=(10, 4 * len(batch_errors)))

        if len(batch_errors) == 1:
            axes = np.expand_dims(axes, axis=0)

        for row_idx, record in enumerate(batch_errors):
            # 加载并转换 RGB
            img_s = cv2.imread(record["spatial_image_path"])
            img_s = cv2.cvtColor(img_s, cv2.COLOR_BGR2RGB)
            
            img_f = cv2.imread(record["fft_image_path"])
            img_f = cv2.cvtColor(img_f, cv2.COLOR_BGR2RGB)

            file_name = Path(record["spatial_image_path"]).name
            title_text = (
                f"文件名: {file_name}\n"
                f"真实标签: {record['true_label']} | 预测标签: {record['pred_label']}\n"
                f"错误置信度: {record['wrong_confidence']:.2f} | 正确类置信度: {record['true_label_confidence']:.2f}\n"
                f"权重配比 (空域: {record['spatial_weight']:.2f} / 频域: {record['fft_weight']:.2f})"
            )

            axes[row_idx, 0].imshow(img_s)
            axes[row_idx, 0].set_title("空域原图", fontsize=11)
            axes[row_idx, 0].axis('off')

            axes[row_idx, 1].imshow(img_f)
            axes[row_idx, 1].set_title("FFT 频域图", fontsize=11)
            axes[row_idx, 1].axis('off')

            # 添加图片说明文字
            fig.text(
                0.5, 
                1.0 - (row_idx / len(batch_errors)) - 0.02, 
                title_text, 
                ha='center', 
                va='top', 
                fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", edgecolor="red", facecolor="mistyrose")
            )

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        page_num = (start_idx // images_per_page) + 1
        save_img_path = output_error_dir / f"error_grid_page_{page_num}.png"
        plt.savefig(save_img_path, dpi=200, bbox_inches='tight')
        plt.close()

    print(f"🖼️  误判图集拼图已输出到文件夹: {output_error_dir}")

if __name__ == "__main__":
    run_error_analysis()


# In[9]:


import pandas as pd
from pathlib import Path
import shutil

# 读取之前生成的错误明细表
csv_path = "error_analysis_results/error_samples.csv"
if not Path(csv_path).exists():
    csv_path = "error_samples.csv"

df = pd.read_csv(csv_path)

# 定义移动的目标根目录
target_spatial_error_dir = Path("error_moved_dataset/spatial_errors")
target_fft_error_dir = Path("error_moved_dataset/fft_errors")
target_spatial_error_dir.mkdir(parents=True, exist_ok=True)
target_fft_error_dir.mkdir(parents=True, exist_ok=True)

moved_count = 0
for idx, row in df.iterrows():
    spatial_src = Path(row["spatial_image_path"])
    fft_src = Path(row["fft_image_path"])
    
    # 按 真实标签->预测标签 建立子文件夹，方便排查是哪两类之间混淆
    sub_folder = f"{row['true_label']}_to_{row['pred_label']}"
    
    spatial_dest_dir = target_spatial_error_dir / sub_folder
    fft_dest_dir = target_fft_error_dir / sub_folder
    spatial_dest_dir.mkdir(parents=True, exist_ok=True)
    fft_dest_dir.mkdir(parents=True, exist_ok=True)
    
    # 移动空域图 (如果想剪切用 shutil.move，如果想复制保留原样用 shutil.copy)
    if spatial_src.exists():
        shutil.move(str(spatial_src), str(spatial_dest_dir / spatial_src.name))
        
    # 移动频域图
    if fft_src.exists():
        shutil.move(str(fft_src), str(fft_dest_dir / fft_src.name))
        
    moved_count += 1

print(f"✅ 成功将 {moved_count} 组错误图像剪切移动至: error_moved_dataset/ 文件夹！")


# In[ ]:




