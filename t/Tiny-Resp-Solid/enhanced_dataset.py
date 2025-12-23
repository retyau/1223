import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from typing import List, Dict, Optional, Tuple
import random
import logging

logger = logging.getLogger(__name__)

class EnhancedCoughVIDDataset(torch.utils.data.Dataset):
    """增强的CoughVID数据集类，支持多种特征和数据增强"""
    
    def __init__(self, 
                 data_dir: str,
                 transform: Optional[transforms.Compose] = None,
                 feature_types: List[str] = ['mfcc'],
                 use_augmentation: bool = False,
                 split_ratio: float = 0.8,
                 is_train: bool = True,
                 seed: int = 42):
        """
        初始化数据集
        
        Args:
            data_dir: 数据根目录
            transform: 图像变换
            feature_types: 使用的特征类型 ['mfcc', 'chroma', 'spectral_contrast']
            use_augmentation: 是否使用数据增强
            split_ratio: 训练/验证集分割比例
            is_train: 是否为训练集
            seed: 随机种子
        """
        self.data_dir = data_dir
        self.transform = transform
        self.feature_types = feature_types
        self.use_augmentation = use_augmentation and is_train
        self.is_train = is_train
        
        # 设置随机种子
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # 加载样本列表
        self.samples = self._load_samples()
        
        # 分割训练/验证集
        if split_ratio < 1.0:
            self._split_dataset(split_ratio)
        
        logger.info(f"数据集初始化完成 - {'训练' if is_train else '验证'}集: {len(self.samples)} 个样本")
    
    def _load_samples(self) -> List[Dict]:
        """加载样本列表"""
        samples = []
        
        # 图像目录
        images_dir = os.path.join(self.data_dir, 'images')
        
        # 特征目录
        features_dir = os.path.join(self.data_dir, 'features')
        
        for label in ['covid', 'healthy']:
            label_images_dir = os.path.join(images_dir, label)
            if not os.path.exists(label_images_dir):
                logger.warning(f"图像目录不存在: {label_images_dir}")
                continue
            
            # 遍历图像文件
            for img_file in os.listdir(label_images_dir):
                if not img_file.endswith('.png'):
                    continue
                
                img_path = os.path.join(label_images_dir, img_file)
                sample_id = img_file.replace('.png', '')
                
                # 检查对应的特征文件是否存在
                feature_files = {}
                for feature_type in self.feature_types:
                    feature_path = os.path.join(features_dir, feature_type, label, f"{sample_id}.npy")
                    if not os.path.exists(feature_path):
                        logger.warning(f"特征文件不存在: {feature_path}")
                        break
                    feature_files[feature_type] = feature_path
                else:
                    # 所有特征文件都存在
                    samples.append({
                        'id': sample_id,
                        'img_path': img_path,
                        'feature_paths': feature_files,
                        'label': label
                    })
        
        logger.info(f"加载了 {len(samples)} 个样本")
        return samples
    
    def _split_dataset(self, split_ratio: float):
        """分割数据集"""
        # 按标签分组
        covid_samples = [s for s in self.samples if s['label'] == 'covid']
        healthy_samples = [s for s in self.samples if s['label'] == 'healthy']
        
        # 随机打乱
        random.shuffle(covid_samples)
        random.shuffle(healthy_samples)
        
        # 分割
        covid_split = int(len(covid_samples) * split_ratio)
        healthy_split = int(len(healthy_samples) * split_ratio)
        
        if self.is_train:
            selected_samples = covid_samples[:covid_split] + healthy_samples[:healthy_split]
        else:
            selected_samples = covid_samples[covid_split:] + healthy_samples[healthy_split:]
        
        self.samples = selected_samples
    
    def _load_image(self, img_path: str) -> torch.Tensor:
        """加载图像"""
        try:
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img
        except Exception as e:
            logger.error(f"加载图像失败 {img_path}: {str(e)}")
            # 返回零张量
            return torch.zeros(3, 224, 224)
    
    def _load_features(self, feature_paths: Dict[str, str]) -> Dict[str, torch.Tensor]:
        """加载特征"""
        features = {}
        for feature_type, path in feature_paths.items():
            try:
                feature = np.load(path)
                features[feature_type] = torch.FloatTensor(feature)
            except Exception as e:
                logger.error(f"加载特征失败 {path}: {str(e)}")
                # 返回零张量
                if feature_type == 'mfcc':
                    features[feature_type] = torch.zeros(20, 500)
                elif feature_type == 'chroma':
                    features[feature_type] = torch.zeros(12, 500)
                else:
                    features[feature_type] = torch.zeros(1, 500)
        
        return features
    
    def _augment_features(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """特征增强"""
        augmented_features = {}
        
        for feature_type, feature in features.items():
            aug_feature = feature.clone()
            
            # 随机选择增强方法
            aug_method = random.choice(['noise', 'mask', 'shift'])
            
            if aug_method == 'noise':
                # 添加噪声
                noise = torch.randn_like(aug_feature) * 0.01
                aug_feature = aug_feature + noise
            elif aug_method == 'mask':
                # 随机掩码
                mask_len = random.randint(10, 50)  # 掩码长度
                mask_start = random.randint(0, aug_feature.shape[1] - mask_len)
                aug_feature[:, mask_start:mask_start+mask_len] = 0
            elif aug_method == 'shift':
                # 时间偏移
                shift_amount = random.randint(-20, 20)
                if shift_amount > 0:
                    aug_feature = torch.cat([aug_feature[:, shift_amount:], aug_feature[:, :shift_amount]], dim=1)
                else:
                    aug_feature = torch.cat([aug_feature[:, shift_amount:], aug_feature[:, :shift_amount]], dim=1)
            
            augmented_features[feature_type] = aug_feature
        
        return augmented_features
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, index: int) -> Tuple[Tuple[torch.Tensor, Dict[str, torch.Tensor]], torch.Tensor]:
        """获取单个样本"""
        sample = self.samples[index]
        
        # 加载图像
        image = self._load_image(sample['img_path'])
        
        # 加载特征
        features = self._load_features(sample['feature_paths'])
        
        # 数据增强
        if self.use_augmentation and random.random() < 0.5:
            features = self._augment_features(features)
        
        # 标签编码
        label = torch.tensor([1.0] if sample['label'] == 'covid' else [0.0])
        
        return (image, features), label
    
    def get_class_weights(self) -> torch.Tensor:
        """计算类别权重（用于处理类别不平衡）"""
        covid_count = sum(1 for s in self.samples if s['label'] == 'covid')
        healthy_count = sum(1 for s in self.samples if s['label'] == 'healthy')
        total = len(self.samples)
        
        weight_covid = total / (2 * covid_count) if covid_count > 0 else 1.0
        weight_healthy = total / (2 * healthy_count) if healthy_count > 0 else 1.0
        
        return torch.tensor([weight_healthy, weight_covid])

def get_data_loaders(data_dir: str,
                    batch_size: int = 32,
                    num_workers: int = 4,
                    feature_types: List[str] = ['mfcc'],
                    use_augmentation: bool = True) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    获取训练和验证数据加载器
    
    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        num_workers: 工作进程数
        feature_types: 特征类型列表
        use_augmentation: 是否使用数据增强
    
    Returns:
        训练和验证数据加载器
    """
    # 图像变换
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    train_dataset = EnhancedCoughVIDDataset(
        data_dir=data_dir,
        transform=train_transform,
        feature_types=feature_types,
        use_augmentation=use_augmentation,
        is_train=True
    )
    
    val_dataset = EnhancedCoughVIDDataset(
        data_dir=data_dir,
        transform=val_transform,
        feature_types=feature_types,
        use_augmentation=False,
        is_train=False
    )
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

def test_dataset():
    """测试数据集功能"""
    # 创建测试数据
    data_dir = 'CoughVID_Enhanced'
    
    if not os.path.exists(data_dir):
        print(f"数据目录不存在: {data_dir}")
        print("请先运行 enhanced_data_processing.py 生成数据")
        return
    
    # 测试数据集
    dataset = EnhancedCoughVIDDataset(
        data_dir=data_dir,
        feature_types=['mfcc', 'chroma'],
        use_augmentation=True,
        is_train=True
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    # 测试单个样本
    if len(dataset) > 0:
        (img, features), label = dataset[0]
        print(f"图像形状: {img.shape}")
        print(f"特征形状: {[(k, v.shape) for k, v in features.items()]}")
        print(f"标签: {label}")
    
    # 测试数据加载器
    train_loader, val_loader = get_data_loaders(
        data_dir=data_dir,
        batch_size=4,
        feature_types=['mfcc', 'chroma']
    )
    
    print(f"训练批次数量: {len(train_loader)}")
    print(f"验证批次数量: {len(val_loader)}")
    
    # 测试一个批次
    for (imgs, features_batch), labels_batch in train_loader:
        print(f"批次图像形状: {imgs.shape}")
        print(f"批次特征形状: {[(k, v.shape) for k, v in features_batch.items()]}")
        print(f"批次标签形状: {labels_batch.shape}")
        break

if __name__ == "__main__":
    test_dataset()