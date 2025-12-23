import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math
from typing import Dict, Tuple, Optional


class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block for channel attention"""
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class AdvancedAudioEncoder(nn.Module):
    """Advanced audio encoder with multi-scale features"""
    
    def __init__(self, input_dims: Dict[str, Tuple[int, int]], output_dim: int = 512):
        super().__init__()
        
        self.input_dims = input_dims
        self.encoders = nn.ModuleDict()
        
        # Create specialized encoder for each feature type
        for feat_name, (height, width) in input_dims.items():
            if feat_name == 'mfcc':
                encoder = self._build_mfcc_encoder(height, output_dim // 2)
            elif feat_name == 'chroma':
                encoder = self._build_chroma_encoder(height, output_dim // 4)
            elif feat_name == 'spectral_contrast':
                encoder = self._build_spectral_encoder(height, output_dim // 4)
            else:
                encoder = self._build_generic_encoder(height, output_dim // 4)
            
            self.encoders[feat_name] = encoder
        
        # Fusion layer
        total_output_dim = sum([output_dim // 2 if k == 'mfcc' else output_dim // 4 
                               for k in input_dims.keys()])
        self.fusion = nn.Sequential(
            nn.Linear(total_output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
    
    def _build_mfcc_encoder(self, input_height: int, output_dim: int):
        """Specialized MFCC encoder with temporal modeling"""
        return nn.Sequential(
            # 1D CNN for temporal patterns
            nn.Conv1d(input_height, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            
            # Multi-scale temporal convolution
            nn.ModuleList([
                nn.Conv1d(64, 32, kernel_size=k, padding=k//2)
                for k in [3, 5, 7]
            ]),
            
            # Temporal attention
            nn.MultiheadAttention(32 * 3, num_heads=4, dropout=0.1),
            
            # Output projection
            nn.Linear(32 * 3, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
    
    def _build_chroma_encoder(self, input_height: int, output_dim: int):
        """Chroma feature encoder"""
        return nn.Sequential(
            nn.Conv1d(input_height, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True)
        )
    
    def _build_spectral_encoder(self, input_height: int, output_dim: int):
        """Spectral contrast encoder"""
        return nn.Sequential(
            nn.Conv1d(input_height, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True)
        )
    
    def _build_generic_encoder(self, input_height: int, output_dim: int):
        """Generic encoder for other feature types"""
        return nn.Sequential(
            nn.Conv1d(input_height, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        feature_vectors = []
        
        for feat_name, feat_tensor in features.items():
            if feat_name in self.encoders:
                x = feat_tensor  # [B, H, W]
                
                if feat_name == 'mfcc':
                    # Special processing for MFCC
                    conv_layers = self.encoders[feat_name][1]  # Get ModuleList
                    conv_outputs = []
                    
                    # Base convolution
                    x = self.encoders[feat_name][0](x)  # Conv1d
                    x = self.encoders[feat_name][1](x)  # BatchNorm
                    x = self.encoders[feat_name][2](x)  # ReLU
                    
                    # Multi-scale convolutions
                    for conv_layer in conv_layers:
                        conv_out = conv_layer(x)
                        conv_outputs.append(conv_out)
                    
                    # Concatenate multi-scale features
                    x = torch.cat(conv_outputs, dim=1)  # [B, 96, W]
                    
                    # Temporal attention
                    x = x.permute(2, 0, 1)  # [W, B, 96] for attention
                    attn_out, _ = self.encoders[feat_name][3](x, x, x)
                    attn_out = attn_out.permute(1, 2, 0)  # [B, 96, W]
                    
                    # Global pooling
                    x = F.adaptive_avg_pool1d(attn_out, 1).squeeze(-1)  # [B, 96]
                    
                    # Final projection
                    x = self.encoders[feat_name][4](x)  # Linear
                    x = self.encoders[feat_name][5](x)  # LayerNorm
                    x = self.encoders[feat_name][6](x)  # ReLU
                    x = self.encoders[feat_name][7](x)  # Dropout
                else:
                    # Standard processing for other features
                    x = self.encoders[feat_name](x)
                
                feature_vectors.append(x)
        
        # Fuse all features
        if feature_vectors:
            fused = torch.cat(feature_vectors, dim=1)
            fused = self.fusion(fused)
        else:
            # Fallback if no features
            fused = torch.zeros(features[next(iter(features.keys()))].size(0), 
                              512, device=features[next(iter(features.keys()))].device)
        
        return fused


class HighPerformanceTeacherModel(nn.Module):
    """High-performance teacher model with advanced architecture"""
    
    def __init__(self, 
                 num_classes: int = 2,
                 img_backbone: str = 'efficientnet_b4',
                 audio_feature_dims: Optional[Dict[str, Tuple[int, int]]] = None,
                 dropout_rate: float = 0.3):
        super().__init__()
        
        if audio_feature_dims is None:
            audio_feature_dims = {'mfcc': (20, 500), 'chroma': (12, 500)}
        
        # Advanced image encoder with SE blocks
        self.img_encoder = self._build_advanced_image_encoder(img_backbone)
        
        # Advanced audio encoder
        self.audio_encoder = AdvancedAudioEncoder(audio_feature_dims, output_dim=512)
        
        # Cross-modal attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=512, num_heads=8, dropout=dropout_rate, batch_first=True
        )
        
        # Fusion and classification layers
        self.fusion_layer = nn.Sequential(
            nn.Linear(1024, 1024),  # img + audio features
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            # Residual blocks
            self._create_residual_block(1024, 512),
            self._create_residual_block(512, 512),
            
            nn.Dropout(dropout_rate)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        # Temperature scaling for calibration
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        
        # Store attention weights for interpretability
        self.last_attention_weights = None
    
    def _build_advanced_image_encoder(self, backbone: str):
        """Build advanced image encoder with attention mechanisms"""
        if backbone == 'efficientnet_b4':
            from torchvision.models import efficientnet_b4
            base_model = efficientnet_b4(pretrained=True)
            feature_dim = 1792
        elif backbone == 'resnet50':
            base_model = models.resnet50(pretrained=True)
            feature_dim = 2048
        elif backbone == 'vit_b16':
            from torchvision.models import vit_b_16
            base_model = vit_b_16(pretrained=True)
            feature_dim = 768
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Remove classification layer
        if hasattr(base_model, 'classifier'):
            base_model.classifier = nn.Identity()
        elif hasattr(base_model, 'fc'):
            base_model.fc = nn.Identity()
        elif hasattr(base_model, 'heads'):
            base_model.heads = nn.Identity()
        
        # Add SE blocks and projection
        if backbone.startswith('efficientnet') or backbone.startswith('resnet'):
            # For CNN-based models
            base_model = nn.Sequential(
                base_model,
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(feature_dim, 512),
                nn.LayerNorm(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2)
            )
        else:
            # For Vision Transformer
            base_model = nn.Sequential(
                base_model,
                nn.Linear(feature_dim, 512),
                nn.LayerNorm(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2)
            )
        
        return base_model
    
    def _create_residual_block(self, in_dim: int, out_dim: int):
        """Create a residual block"""
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
    
    def forward(self, img: torch.Tensor, audio_features: Dict[str, torch.Tensor], 
                return_features: bool = False, return_attention: bool = False):
        # Extract image features
        img_features = self.img_encoder(img)  # [B, 512]
        
        # Extract audio features
        audio_features_encoded = self.audio_encoder(audio_features)  # [B, 512]
        
        # Cross-modal attention
        # Stack features for attention: [B, 2, 512] (2 modalities)
        features_stack = torch.stack([img_features, audio_features_encoded], dim=1)
        
        attended_features, attention_weights = self.cross_attention(
            features_stack, features_stack, features_stack
        )
        
        # Store attention weights for interpretability
        self.last_attention_weights = attention_weights
        
        # Flatten attended features
        attended_flat = attended_features.view(attended_features.size(0), -1)  # [B, 1024]
        
        # Add residual connection
        combined_features = attended_flat + torch.cat([img_features, audio_features_encoded], dim=1)
        
        # Fusion layers
        fused_features = self.fusion_layer(combined_features)
        
        # Classification with temperature scaling
        logits = self.classifier(fused_features) / self.temperature
        
        if return_features and return_attention:
            return logits, fused_features, attention_weights
        elif return_features:
            return logits, fused_features
        elif return_attention:
            return logits, attention_weights
        
        return logits
    
    def get_features(self, img: torch.Tensor, audio_features: Dict[str, torch.Tensor]):
        """Extract features for knowledge distillation"""
        with torch.no_grad():
            _, features, _ = self.forward(img, audio_features, return_features=True, return_attention=True)
        return features
    
    def get_attention_maps(self, img: torch.Tensor, audio_features: Dict[str, torch.Tensor]):
        """Get attention maps for interpretability"""
        with torch.no_grad():
            _, attention_weights = self.forward(img, audio_features, return_attention=True)
        return attention_weights
    
    def predict_proba(self, img: torch.Tensor, audio_features: Dict[str, torch.Tensor]):
        """Get calibrated probabilities"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(img, audio_features)
            probabilities = F.softmax(logits, dim=1)
        return probabilities


class OptimizedStudentModel(nn.Module):
    """Optimized student model for mobile deployment"""
    
    def __init__(self, 
                 num_classes: int = 2,
                 img_backbone: str = 'mobilenet_v3_large',
                 audio_feature_dims: Optional[Dict[str, Tuple[int, int]]] = None,
                 dropout_rate: float = 0.2):
        super().__init__()
        
        if audio_feature_dims is None:
            audio_feature_dims = {'mfcc': (20, 500)}
        
        # Lightweight image encoder
        self.img_encoder = self._build_lightweight_image_encoder(img_backbone)
        
        # Lightweight audio encoder
        self.audio_encoder = self._build_lightweight_audio_encoder(audio_feature_dims)
        
        # Efficient fusion
        self.fusion = nn.Sequential(
            nn.Linear(self._get_fusion_dim(img_backbone, audio_feature_dims), 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            # Depthwise separable convolution for efficiency
            nn.Conv1d(1, 1, kernel_size=3, padding=1, groups=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        
        # Lightweight classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        # Learnable temperature for distillation
        self.temperature = nn.Parameter(torch.ones(1))
    
    def _build_lightweight_image_encoder(self, backbone: str):
        """Build lightweight image encoder"""
        if backbone == 'mobilenet_v3_large':
            from torchvision.models import mobilenet_v3_large
            base_model = mobilenet_v3_large(pretrained=True)
            feature_dim = 960
        elif backbone == 'mobilenet_v3_small':
            from torchvision.models import mobilenet_v3_small
            base_model = mobilenet_v3_small(pretrained=True)
            feature_dim = 576
        elif backbone == 'efficientnet_b0':
            from torchvision.models import efficientnet_b0
            base_model = efficientnet_b0(pretrained=True)
            feature_dim = 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Remove classifier and add projection
        base_model.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        
        return base_model
    
    def _build_lightweight_audio_encoder(self, audio_feature_dims: Dict[str, Tuple[int, int]]):
        """Build lightweight audio encoder"""
        encoders = nn.ModuleDict()
        
        for feat_name, (height, width) in audio_feature_dims.items():
            if feat_name == 'mfcc':
                encoder = nn.Sequential(
                    # Depthwise separable 1D convolution
                    nn.Conv1d(height, height, kernel_size=3, padding=1, groups=height),
                    nn.BatchNorm1d(height),
                    nn.Conv1d(height, 64, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                    nn.Linear(64, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(inplace=True)
                )
            else:
                encoder = nn.Sequential(
                    nn.Conv1d(height, 32, kernel_size=3, padding=1),
                    nn.BatchNorm1d(32),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                    nn.Linear(32, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(inplace=True)
                )
            
            encoders[feat_name] = encoder
        
        return encoders
    
    def _get_fusion_dim(self, img_backbone: str, audio_feature_dims: Dict[str, Tuple[int, int]]) -> int:
        """Calculate fusion dimension"""
        img_dim = 256  # All image encoders project to 256
        
        audio_dim = 0
        for feat_name in audio_feature_dims.keys():
            if feat_name == 'mfcc':
                audio_dim += 128
            else:
                audio_dim += 64
        
        return img_dim + audio_dim
    
    def forward(self, img: torch.Tensor, audio_features: Dict[str, torch.Tensor], 
                return_features: bool = False):
        # Extract image features
        img_features = self.img_encoder(img)  # [B, 256]
        
        # Extract audio features
        audio_vectors = []
        for feat_name, feat_tensor in audio_features.items():
            if feat_name in self.audio_encoder:
                audio_feat = self.audio_encoder[feat_name](feat_tensor)
                audio_vectors.append(audio_feat)
        
        if audio_vectors:
            audio_features_combined = torch.cat(audio_vectors, dim=1)
        else:
            audio_features_combined = torch.zeros(img_features.size(0), 128, 
                                                device=img_features.device)
        
        # Fuse features
        combined = torch.cat([img_features, audio_features_combined], dim=1)
        fused = self.fusion(combined.unsqueeze(1)).squeeze(1)
        
        # Classification
        logits = self.classifier(fused) / self.temperature
        
        if return_features:
            return logits, fused
        
        return logits
    
    def get_features(self, img: torch.Tensor, audio_features: Dict[str, torch.Tensor]):
        """Extract features for distillation"""
        with torch.no_grad():
            _, features = self.forward(img, audio_features, return_features=True)
        return features


# Utility functions for model initialization
def create_teacher_model(num_classes: int = 2, **kwargs) -> HighPerformanceTeacherModel:
    """Create teacher model with default configuration"""
    return HighPerformanceTeacherModel(num_classes=num_classes, **kwargs)


def create_student_model(num_classes: int = 2, **kwargs) -> OptimizedStudentModel:
    """Create student model with default configuration"""
    return OptimizedStudentModel(num_classes=num_classes, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """Count model parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in MB"""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb