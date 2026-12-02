#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# 1. 路径设置与超参数
# =========================================================
TRAIN_DIR = "/Users/menghuan/Desktop/10.25环境损害图像数据集/train"
TEST_DIR = "/Users/menghuan/Desktop/10.25环境损害图像数据集/test"

BATCH_SIZE = 16
EPOCHS = 5           # 快速微调 5 个轮次即可显现合理性能
LR = 1e-4            # 较小的微调学习率
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前运行设备: {DEVICE}")

# 新建保存混淆矩阵结果的文件夹
save_dir = "./confusion_matrix_output"
os.makedirs(save_dir, exist_ok=True)

# 数据增强与预处理
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =========================================================
# 2. 数据集类定义
# =========================================================
class EnvironmentalDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        for sub_dir in sorted(os.listdir(root_dir)):
            sub_path = os.path.join(root_dir, sub_dir)
            if os.path.isdir(sub_path):
                # 简单映射：目录名包含 real/0 记为 0，其余为 1 (Fake)
                label = 0 if "real" in sub_dir.lower() or "0" in sub_dir else 1
                for fname in os.listdir(sub_path):
                    if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                        self.image_paths.append(os.path.join(sub_path, fname))
                        self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        spatial_img = self.transform(image) if self.transform else transforms.ToTensor()(image)

        # 实时生成频域特征 Tensor
        fft_x = torch.fft.fft2(spatial_img, norm="forward")
        fft_shift = torch.fft.fftshift(fft_x)
        freq_img = torch.abs(fft_shift)

        return spatial_img, freq_img, label

# 加载 DataLoader
train_dataset = EnvironmentalDataset(TRAIN_DIR, transform=transform_train)
test_dataset = EnvironmentalDataset(TEST_DIR, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"数据集加载成功 | 训练集: {len(train_dataset)} 张 | 测试集: {len(test_dataset)} 张")

# =========================================================
# 3. 对比 Baseline 模型结构
# =========================================================
class CNNDetectBaseline(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    def forward(self, spatial, freq):
        return self.backbone(spatial)

class F3NetFrequencyBaseline(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)
    def forward(self, spatial, freq):
        return self.backbone(freq)

class DualStreamConcatBaseline(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.spatial_net = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.spatial_net.fc = nn.Identity()
        self.freq_net = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.freq_net.fc = nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(2048 * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    def forward(self, spatial, freq):
        feat_s = self.spatial_net(spatial)
        feat_f = self.freq_net(freq)
        return self.fc(torch.cat([feat_s, feat_f], dim=1))

# =========================================================
# 绘制并保存混淆矩阵函数
# =========================================================
def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Real(0)", "Fake(1)"],
                yticklabels=["Real(0)", "Fake(1)"])
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.title(f"Confusion Matrix: {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    return cm

# =========================================================
# 4. 微调训练与评估函数
# =========================================================
def train_and_evaluate(model_name, model, train_loader, test_loader, epochs=EPOCHS):
    print(f"\n================ 开始微调: {model_name} ================")
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for spatial_imgs, freq_imgs, labels in train_loader:
            spatial_imgs, freq_imgs, labels = spatial_imgs.to(DEVICE), freq_imgs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(spatial_imgs, freq_imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * spatial_imgs.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss:.4f}")

    # 测试集评估
    model.eval()
    all_targets, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for spatial_imgs, freq_imgs, labels in test_loader:
            spatial_imgs, freq_imgs = spatial_imgs.to(DEVICE), freq_imgs.to(DEVICE)
            outputs = model(spatial_imgs, freq_imgs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            all_targets.extend(labels.numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 保存真实标签与预测标签，用于混淆矩阵
    y_true_arr = np.array(all_targets)
    y_pred_arr = np.array(all_preds)
    np.save(os.path.join(save_dir, f"{model_name}_y_true.npy"), y_true_arr)
    np.save(os.path.join(save_dir, f"{model_name}_y_pred.npy"), y_pred_arr)

    # 绘制混淆矩阵图片
    cm_save_path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    cm = plot_confusion_matrix(y_true_arr, y_pred_arr, model_name, cm_save_path)
    print(f"【{model_name}】混淆矩阵:\n{cm}")

    acc = accuracy_score(all_targets, all_preds) * 100
    auc = roc_auc_score(all_targets, all_probs)
    precision = precision_score(all_targets, all_preds, zero_division=0) * 100
    recall = recall_score(all_targets, all_preds, zero_division=0) * 100
    f1 = f1_score(all_targets, all_preds, zero_division=0) * 100

    print(f"--> {model_name} 测试集 Acc: {acc:.2f}% | AUC: {auc:.4f}")
    return round(acc, 2), round(auc, 4), round(precision, 2), round(recall, 2), round(f1, 2), y_true_arr, y_pred_arr

# =========================================================
# 5. 执行主流程（仅包含三个 Baseline 模型）
# =========================================================
models = {
    "CNNDetect (Wang et al., 2020)": CNNDetectBaseline(),
    "F3Net-Freq (Qian et al., 2020)": F3NetFrequencyBaseline(),
    "Dual-Concat (Baseline)": DualStreamConcatBaseline()
}

results = []
cm_dict = {}

for name, net in models.items():
    acc, auc, prec, rec, f1, yt, yp = train_and_evaluate(name, net, train_loader, test_loader)
    results.append({
        "Method": name,
        "Domain": "Spatial" if "CNNDetect" in name else ("Frequency" if "F3Net" in name else "Dual"),
        "Accuracy (%)": acc,
        "AUC": auc,
        "Precision (%)": prec,
        "Recall (%)": rec,
        "F1-Score (%)": f1
    })
    cm_dict[name] = confusion_matrix(yt, yp)

# 保存全部混淆矩阵字典
np.save(os.path.join(save_dir, "all_confusion_matrix_dict.npy"), cm_dict)

# 打印最终 Baseline 对比表格
df_results = pd.DataFrame(results)
print("\n" + "="*75)
print(" 传统 Baseline 模型对比表格")
print("="*75)
print(df_results.to_string(index=False))
print("="*75)
print(f"\n✅ 所有混淆矩阵图片与预测标签数组已保存在: {save_dir}")
print("保存文件格式说明: *.npy（真实与预测标签数据）, *.png（混淆矩阵热力图）")


# In[ ]:




