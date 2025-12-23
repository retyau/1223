import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math


class CoughVIDModel(nn.Module):
  def __init__(self, base_model, mfcc_in_shape):
    super().__init__()
    self.base_model = base_model
    self.mfcc_model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(mfcc_in_shape[0]*mfcc_in_shape[1], 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 1000),
        nn.ReLU(),
        nn.Dropout(0.2),
    )
    self.classifier = nn.Sequential(
        nn.Linear(2000, 1024),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 2),
    )
  
  def forward(self, img, mfcc):
    out_1 = self.base_model(img)
    out_2 = self.mfcc_model(mfcc)
    out_merged = torch.cat([out_1, out_2], dim=1)
    out = self.classifier(out_merged)
    return out


class MultiModalFeatureExtractor(nn.Module):
    """多模态特征提取器"""
    
    def __init__(self, img_backbone='resnet50', audio_feat_dims=None):
        super().__init__()
        
        if audio_feat_dims is None:
            audio_feat_dims = {'mfcc': (20, 500), 'chroma': (12, 500)}
        
        # 图像特征提取器
        if img_backbone == 'resnet50':
            self.img_encoder = models.resnet50(pretrained=True)
            img_feat_dim = 2048
        elif img_backbone == 'efficientnet_b4':
            from torchvision.models import efficientnet_b4
            self.img_encoder = efficientnet_b4(pretrained=True)
            img_feat_dim = 1792
        elif img_backbone == 'vit_b16':
            from torchvision.models import vit_b_16
            self.img_encoder = vit_b_16(pretrained=True)
            img_feat_dim = 768
        else:
            raise ValueError(f"Unsupported image backbone: {img_backbone}")
        
        # 移除分类层
        self.img_encoder = nn.Sequential(*list(self.img_encoder.children())[:-1])
        
        # 音频特征编码器
        self.audio_encoders = nn.ModuleDict()
        audio_feat_dims_combined = 0
        
        for feat_name, (height, width) in audio_feat_dims.items():
            encoder = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(128, 256)
            )
            self.audio_encoders[feat_name] = encoder
            audio_feat_dims_combined += 256
        
        # 融合层
        self.fusion_dim = img_feat_dim + audio_feat_dims_combined
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.fusion_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    
    def forward(self, img, audio_features):
        # 图像特征
        img_feat = self.img_encoder(img)  # [B, C, 1, 1]
        img_feat = img_feat.view(img_feat.size(0), -1)  # [B, C]
        
        # 音频特征
        audio_feats = []
        for feat_name, feat_tensor in audio_features.items():
            if feat_name in self.audio_encoders:
                # 添加通道维度 [B, H, W] -> [B, 1, H, W]
                feat_tensor = feat_tensor.unsqueeze(1)
                audio_feat = self.audio_encoders[feat_name](feat_tensor)
                audio_feats.append(audio_feat)
        
        if audio_feats:
            audio_feat = torch.cat(audio_feats, dim=1)
        else:
            audio_feat = torch.zeros(img_feat.size(0), 256, device=img_feat.device)
        
        # 特征融合
        combined_feat = torch.cat([img_feat, audio_feat], dim=1)
        fused_feat = self.fusion_layer(combined_feat)
        
        return fused_feat


class TeacherModel(nn.Module):
    """教师模型：高性能大模型"""
    
    def __init__(self, num_classes=2, img_backbone='efficientnet_b4', 
                 audio_feat_dims=None, dropout_rate=0.3):
        super().__init__()
        
        # 特征提取器
        self.feature_extractor = MultiModalFeatureExtractor(
            img_backbone=img_backbone, 
            audio_feat_dims=audio_feat_dims
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(embed_dim=512, num_heads=8, dropout=dropout_rate)
        
        # 保存最后的注意力权重用于可视化
        self.last_attention_weights = None
        
    def forward(self, img, audio_features, return_features=False):
        # 提取特征
        features = self.feature_extractor(img, audio_features)
        
        # 应用注意力机制
        features = features.unsqueeze(1)  # [B, 1, 512]
        attended_features, attention_weights = self.attention(features, features, features)
        attended_features = attended_features.squeeze(1)  # [B, 512]
        self.last_attention_weights = attention_weights.squeeze(1)  # [B, 512]
        
        # 残差连接
        enhanced_features = features.squeeze(1) + attended_features
        
        # 分类
        logits = self.classifier(enhanced_features)
        
        if return_features:
            return logits, enhanced_features
        return logits
    
    def get_features(self, img, audio_features):
        """获取特征用于蒸馏"""
        features = self.feature_extractor(img, audio_features)
        features = features.unsqueeze(1)  # [B, 1, 512]
        attended_features, _ = self.attention(features, features, features)
        attended_features = attended_features.squeeze(1)  # [B, 512]
        enhanced_features = features.squeeze(1) + attended_features
        return enhanced_features
    
    def get_attention_maps(self, img, audio_features):
        """获取注意力图用于蒸馏"""
        self.forward(img, audio_features)
        return self.last_attention_weights


class StudentModel(nn.Module):
    """学生模型：轻量级小模型"""
    
    def __init__(self, num_classes=2, img_backbone='mobilenet_v3_large', 
                 audio_feat_dims=None, dropout_rate=0.2):
        super().__init__()
        
        # 轻量级图像编码器
        if img_backbone == 'mobilenet_v3_large':
            from torchvision.models import mobilenet_v3_large
            self.img_encoder = mobilenet_v3_large(pretrained=True)
            img_feat_dim = 960
        elif img_backbone == 'efficientnet_b0':
            from torchvision.models import efficientnet_b0
            self.img_encoder = efficientnet_b0(pretrained=True)
            img_feat_dim = 1280
        elif img_backbone == 'mobilenet_v3_small':
            from torchvision.models import mobilenet_v3_small
            self.img_encoder = mobilenet_v3_small(pretrained=True)
            img_feat_dim = 576
        else:
            raise ValueError(f"Unsupported image backbone: {img_backbone}")
        
        # 移除分类层
        self.img_encoder = nn.Sequential(*list(self.img_encoder.children())[:-1])
        
        # 轻量级音频编码器
        self.audio_encoder = nn.ModuleDict()
        audio_feat_dims_combined = 0
        
        if audio_feat_dims is None:
            audio_feat_dims = {'mfcc': (20, 500)}
        
        for feat_name, (height, width) in audio_feat_dims.items():
            if feat_name == 'mfcc':
                encoder = nn.Sequential(
                    nn.Conv1d(height, 32, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm1d(32),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                    nn.Linear(64, 128)
                )
            else:
                encoder = nn.Sequential(
                    nn.Conv1d(height, 16, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm1d(16),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                    nn.Linear(16, 64)
                )
            
            self.audio_encoder[feat_name] = encoder
            audio_feat_dims_combined += 128 if feat_name == 'mfcc' else 64
        
        # 轻量级融合层
        self.fusion_dim = img_feat_dim + audio_feat_dims_combined
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        # 简单的注意力机制（用于蒸馏）
        self.attention_weights = None
    
    def forward(self, img, audio_features, return_features=False):
        # 图像特征
        img_feat = self.img_encoder(img)
        img_feat = img_feat.view(img_feat.size(0), -1)
        
        # 音频特征
        audio_feats = []
        for feat_name, feat_tensor in audio_features.items():
            if feat_name in self.audio_encoder:
                audio_feat = self.audio_encoder[feat_name](feat_tensor)
                audio_feats.append(audio_feat)
        
        if audio_feats:
            audio_feat = torch.cat(audio_feats, dim=1)
        else:
            audio_feat = torch.zeros(img_feat.size(0), 128, device=img_feat.device)
        
        # 特征融合
        combined_feat = torch.cat([img_feat, audio_feat], dim=1)
        fused_feat = self.fusion_layer(combined_feat)
        
        # 简单的注意力权重计算（用于蒸馏）
        self.attention_weights = torch.sigmoid(fused_feat)
        
        # 分类
        logits = self.classifier(fused_feat)
        
        if return_features:
            return logits, fused_feat
        return logits
    
    def get_features(self, img, audio_features):
        """获取特征用于蒸馏"""
        # 图像特征
        img_feat = self.img_encoder(img)
        img_feat = img_feat.view(img_feat.size(0), -1)
        
        # 音频特征
        audio_feats = []
        for feat_name, feat_tensor in audio_features.items():
            if feat_name in self.audio_encoder:
                audio_feat = self.audio_encoder[feat_name](feat_tensor)
                audio_feats.append(audio_feat)
        
        if audio_feats:
            audio_feat = torch.cat(audio_feats, dim=1)
        else:
            audio_feat = torch.zeros(img_feat.size(0), 128, device=img_feat.device)
        
        # 特征融合
        combined_feat = torch.cat([img_feat, audio_feat], dim=1)
        fused_feat = self.fusion_layer(combined_feat)
        
        return fused_feat
    
    def get_attention_maps(self, img, audio_features):
        """获取注意力图用于蒸馏"""
        self.forward(img, audio_features)
        return self.attention_weights


class KnowledgeDistillationLoss(nn.Module):
    """知识蒸馏损失函数"""
    
    def __init__(self, temperature=4.0, alpha=0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits, labels):
        # 硬标签损失
        hard_loss = self.ce_loss(student_logits, labels)
        
        # 软标签损失
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_loss = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)
        
        # 组合损失
        total_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
        
        return total_loss, hard_loss, soft_loss


class FeatureDistillationLoss(nn.Module):
    """特征蒸馏损失函数"""
    
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, student_features, teacher_features):
        return self.mse_loss(student_features, teacher_features)


class AttentionDistillationLoss(nn.Module):
    """注意力蒸馏损失函数"""
    
    def __init__(self):
        super().__init__()
        self.cosine_loss = nn.CosineEmbeddingLoss()
    
    def forward(self, student_attention, teacher_attention):
        # 计算注意力图的相似度
        target = torch.ones(student_attention.size(0), device=student_attention.device)
        return self.cosine_loss(student_attention, teacher_attention, target)