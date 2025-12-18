import os
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from PIL import Image, ImageFile

# 防止部分图片截断报错
ImageFile.LOAD_TRUNCATED_IMAGES = True 

# 机器学习库
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
from skimage.feature import hog

# 深度学习库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ============================================
# 1. 全局配置
# ============================================
CONFIG = {
    'data_root': r"Z:\CV_Final_Project\data",
    'output_dir': r"Z:\CV_Final_Project\outputs",
    'seed': 2025,
    'img_size': 224,      # ResNet 标准输入
    'batch_size': 32,
    'epochs': 8,          # 迁移学习不需要太多轮
    'lr': 1e-4,           
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# 确保输出目录存在
os.makedirs(CONFIG['output_dir'], exist_ok=True)

# 固定随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

set_seed(CONFIG['seed'])
print(f"🚀 运行硬件: {CONFIG['device']} (RTX 5070 Ready)")

# ============================================
# 2. 强健的数据加载 (自动剔除坏图)
# ============================================
def load_and_clean_data():
    """
    扫描目录，尝试打开每一张图。
    如果打不开，就从列表里剔除，保证数据和标签永远对齐。
    """
    print("\n[Data] 正在扫描并清洗数据集 (剔除坏图)...")
    
    # 类别映射
    classes = {'cats': 0, 'dogs': 1}
    valid_paths = []
    valid_labels = []
    
    for class_name, label in classes.items():
        folder_path = os.path.join(CONFIG['data_root'], class_name)
        if not os.path.exists(folder_path):
            print(f"警告: 文件夹不存在 {folder_path}")
            continue
            
        files = os.listdir(folder_path)
        for f in tqdm(files, desc=f"Checking {class_name}"):
            file_path = os.path.join(folder_path, f)
            # 1. 检查扩展名
            if not f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            
            # 2. 尝试打开 (关键步骤)
            try:
                with Image.open(file_path) as img:
                    img.verify() # 快速校验文件头
                valid_paths.append(file_path)
                valid_labels.append(label)
            except Exception:
                pass # 默默跳过坏图

    print(f"✅ 数据清洗完成。有效图片总数: {len(valid_paths)}")
    return np.array(valid_paths), np.array(valid_labels)

# 加载并划分数据
all_paths, all_labels = load_and_clean_data()

# 再次检查数据量
if len(all_paths) < 100:
    raise ValueError("有效图片太少，请检查数据文件夹是否正确！")

X_train_paths, X_test_paths, y_train, y_test = train_test_split(
    all_paths, all_labels, test_size=0.2, random_state=CONFIG['seed'], stratify=all_labels
)

# ============================================
# 3. 任务一：HOG + SVM
# ============================================
def run_hog_svm():
    print("\n" + "="*40)
    print("🤖 任务一: HOG特征 + SVM分类器")
    print("="*40)
    
    def get_hog_features(paths):
        features = []
        print("⏳ 正在提取HOG特征 (CPU)...")
        for p in tqdm(paths):
            img = Image.open(p).convert('L').resize((128, 128))
            fd = hog(np.array(img), orientations=9, pixels_per_cell=(16, 16),
                     cells_per_block=(2, 2), visualize=False)
            features.append(fd)
        return np.array(features)

    # 1. 提取特征
    X_train_hog = get_hog_features(X_train_paths)
    X_test_hog = get_hog_features(X_test_paths)
    
    # 2. 网格搜索 (Grid Search)
    print("🔍 开始 Grid Search 寻找最佳 SVM 参数...")
    param_grid = {
        'C': [1, 10], 
        'kernel': ['linear'] 
    }
    svc = SVC(probability=True, random_state=CONFIG['seed'])
    clf = GridSearchCV(svc, param_grid, cv=3, n_jobs=-1, verbose=1)
    
    t0 = time.time()
    clf.fit(X_train_hog, y_train)
    
    print(f"🏆 SVM 最佳参数: {clf.best_params_}")
    best_model = clf.best_estimator_
    
    # 3. 推理与评估
    t0 = time.time()
    y_pred = best_model.predict(X_test_hog)
    y_prob = best_model.predict_proba(X_test_hog)[:, 1]
    infer_time = time.time() - t0
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    latency = (infer_time / len(y_test)) * 1000 # ms
    
    print(f"📊 [SVM 结果] Acc: {acc:.4f} | AUC: {auc:.4f} | Latency: {latency:.2f} ms/img")
    
    return {'acc': acc, 'auc': auc, 'latency': latency, 'y_prob': y_prob}

# ============================================
# 4. 任务二：CNN (ResNet18 迁移学习)
# ============================================
class CatDogDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert('RGB')
        except:
            new_idx = random.randint(0, len(self.paths)-1)
            return self.__getitem__(new_idx)
            
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        if self.transform:
            img = self.transform(img)
        return img, label

def run_cnn():
    print("\n" + "="*40)
    print("🧠 任务二: 深度学习 CNN (ResNet18)")
    print("="*40)
    
    # 数据增强
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(CONFIG['img_size']),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_tf = transforms.Compose([
        transforms.Resize((CONFIG['img_size'], CONFIG['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_loader = DataLoader(CatDogDataset(X_train_paths, y_train, train_tf), 
                             batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0)
    test_loader = DataLoader(CatDogDataset(X_test_paths, y_test, test_tf), 
                            batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)
    
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(CONFIG['device'])
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    
    # 训练循环
    loss_list = []
    for epoch in range(CONFIG['epochs']):
        model.train()
        run_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}")
        for imgs, lbls in pbar:
            imgs, lbls = imgs.to(CONFIG['device']), lbls.to(CONFIG['device'])
            
            optimizer.zero_grad()
            out = model(imgs).squeeze(1)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        loss_list.append(run_loss/len(train_loader))

    # 绘制 Loss 曲线
    plt.figure()
    plt.plot(loss_list)
    plt.title('CNN Training Loss')
    plt.savefig(os.path.join(CONFIG['output_dir'], 'cnn_loss.png'))
    plt.close()

    # 推理
    model.eval()
    all_preds, all_probs, all_labels_list = [], [], []
    
    print("⏳ 正在进行 GPU 推理...")
    t0 = time.time()
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(CONFIG['device'])
            out = model(imgs).squeeze(1)
            probs = torch.sigmoid(out)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend((probs > 0.5).cpu().numpy().astype(int))
            all_labels_list.extend(lbls.numpy())
            
    infer_time = time.time() - t0
    latency = (infer_time / len(all_labels_list)) * 1000
    
    acc = accuracy_score(all_labels_list, all_preds)
    auc = roc_auc_score(all_labels_list, all_probs)
    
    print(f"📊 [CNN 结果] Acc: {acc:.4f} | AUC: {auc:.4f} | Latency: {latency:.2f} ms/img")
    
    return {
        'acc': acc, 'auc': auc, 'latency': latency, 
        'y_prob': np.array(all_probs), 'y_pred': np.array(all_preds), 'y_true': np.array(all_labels_list)
    }

# ============================================
# 5. 结果可视化与报告生成 (核心部分)
# ============================================
def generate_report(res_svm, res_cnn):
    print("\n" + "="*40)
    print("📝 生成对比报告")
    print("="*40)
    
    # 1. ROC 曲线对比
    plt.figure(figsize=(8, 6))
    fpr_svm, tpr_svm, _ = roc_curve(y_test, res_svm['y_prob'])
    fpr_cnn, tpr_cnn, _ = roc_curve(res_cnn['y_true'], res_cnn['y_prob'])
    
    plt.plot(fpr_svm, tpr_svm, label=f"HOG+SVM (AUC={res_svm['auc']:.3f})")
    plt.plot(fpr_cnn, tpr_cnn, label=f"ResNet18 (AUC={res_cnn['auc']:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.savefig(os.path.join(CONFIG['output_dir'], 'final_roc.png'))
    
    # 2. 核心指标对比图
    fig, ax1 = plt.subplots(figsize=(10, 6))
    labels = ['Accuracy', 'Latency (ms)']
    x = np.arange(len(labels))
    width = 0.35
    
    ax1.set_ylabel('Accuracy (Higher is better)')
    bar1 = ax1.bar(x - width/2, [res_svm['acc'], res_cnn['acc']], width, label='Accuracy', color='tab:blue')
    ax1.set_ylim(0, 1.1)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Latency ms (Lower is better)')
    bar2 = ax2.bar(x + width/2, [res_svm['latency'], res_cnn['latency']], width, label='Latency', color='tab:orange')
    
    ax1.bar_label(bar1, fmt='%.2f')
    ax2.bar_label(bar2, fmt='%.1f ms')
    plt.title('Performance Comparison: SVM vs CNN')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['SVM', 'CNN'])
    
    lines, lbs = ax1.get_legend_handles_labels()
    lines2, lbs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, lbs + lbs2, loc='upper center')
    plt.savefig(os.path.join(CONFIG['output_dir'], 'final_metrics.png'))
    
    # 获取预测结果以便绘图
    preds = res_cnn['y_pred']
    trues = res_cnn['y_true']

    # 3. 错误案例分析 (Failure Cases) - 随机采样
    bad_indices = np.where(preds != trues)[0]
    if len(bad_indices) > 0:
        plt.figure(figsize=(15, 3))
        # 随机挑5张，避免每次都是同一张坏图
        show_count = min(5, len(bad_indices))
        if len(bad_indices) > show_count:
            chosen_indices = np.random.choice(bad_indices, show_count, replace=False)
        else:
            chosen_indices = bad_indices
            
        for i, idx in enumerate(chosen_indices):
            img_path = X_test_paths[idx]
            img = Image.open(img_path)
            t_cls = "Dog" if trues[idx] == 1 else "Cat"
            p_cls = "Dog" if preds[idx] == 1 else "Cat"
            
            plt.subplot(1, 5, i+1)
            plt.imshow(img)
            plt.title(f"True:{t_cls}\nPred:{p_cls}", color='red')
            plt.axis('off')
        plt.savefig(os.path.join(CONFIG['output_dir'], 'final_bad_cases.png'))
        print(f"⚠️ 已生成错误分析图 (随机采样): final_bad_cases.png")

    # 4. 正确案例展示 (Success Cases) - 随机采样
    good_indices = np.where(preds == trues)[0]
    if len(good_indices) > 0:
        plt.figure(figsize=(15, 3))
        # 随机挑5张预测对的
        show_count = min(5, len(good_indices))
        random_good = np.random.choice(good_indices, show_count, replace=False)
        for i, idx in enumerate(random_good):
            img_path = X_test_paths[idx]
            img = Image.open(img_path)
            t_cls = "Dog" if trues[idx] == 1 else "Cat"
            
            plt.subplot(1, 5, i+1)
            plt.imshow(img)
            plt.title(f"Pred: {t_cls}\n(Correct)", color='green')
            plt.axis('off')
        plt.savefig(os.path.join(CONFIG['output_dir'], 'final_success_cases.png'))
        print(f"✅ 已生成正确案例图: final_success_cases.png")
    
    print(f"\n🎉 全部任务完成！请打开文件夹查看所有结果: {CONFIG['output_dir']}")

# ============================================
# 主程序
# ============================================
if __name__ == "__main__":
    # 1. 运行 HOG + SVM
    svm_results = run_hog_svm()
    
    # 2. 运行 CNN
    cnn_results = run_cnn()
    
    # 3. 生成详细报告图表
    generate_report(svm_results, cnn_results)