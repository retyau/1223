#!/usr/bin/env python3
"""
增强数据预处理脚本
为知识蒸馏准备高质量数据集
"""

import os
import sys
import librosa
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn import preprocessing
from tqdm import tqdm
import json
import logging
from pathlib import Path
import argparse
import shutil

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_audio_features(audio_path, target_sr=16000):
    """
    提取多种音频特征
    
    Args:
        audio_path: 音频文件路径
        target_sr: 目标采样率
    
    Returns:
        dict: 包含多种特征的字典
    """
    try:
        # 加载音频
        audio, sr = librosa.load(audio_path, sr=target_sr)
        
        # 如果音频太短，填充
        if len(audio) < target_sr:
            audio = np.pad(audio, (0, target_sr - len(audio)), mode='constant')
        
        # 1. Mel频谱图
        spec = librosa.stft(audio)
        spec_mag, _ = librosa.magphase(spec)
        mel_spec = librosa.feature.melspectrogram(S=spec_mag, sr=sr, n_mels=128)
        log_spec = librosa.amplitude_to_db(mel_spec, ref=np.min)
        
        # 2. MFCC特征
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        mfcc = preprocessing.scale(mfcc, axis=1)
        
        # 3. Chroma特征
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma = preprocessing.scale(chroma, axis=1)
        
        # 4. Spectral Contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
        spectral_contrast = preprocessing.scale(spectral_contrast, axis=1)
        
        # 5. Tonnetz
        tonnetz = librosa.feature.tonnetz(y=audio, sr=sr)
        tonnetz = preprocessing.scale(tonnetz, axis=1)
        
        # 6. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y=audio)
        
        # 7. Spectral Rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        
        # 8. Spectral Centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        
        features = {
            'mel_spec': log_spec,
            'mfcc': mfcc,
            'chroma': chroma,
            'spectral_contrast': spectral_contrast,
            'tonnetz': tonnetz,
            'zcr': zcr,
            'spectral_rolloff': spectral_rolloff,
            'spectral_centroid': spectral_centroid
        }
        
        return features
        
    except Exception as e:
        logger.error(f"提取特征失败 {audio_path}: {str(e)}")
        return None


def save_spectrogram_image(spec, save_path):
    """
    保存频谱图图像
    
    Args:
        spec: 频谱图数据
        save_path: 保存路径
    """
    try:
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(spec, sr=16000, x_axis='time', y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel Spectrogram')
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
    except Exception as e:
        logger.error(f"保存频谱图失败 {save_path}: {str(e)}")


def pad_or_truncate_feature(feature, target_shape):
    """
    填充或裁剪特征到目标形状
    
    Args:
        feature: 特征数据
        target_shape: 目标形状 (height, width)
    
    Returns:
        np.array: 处理后的特征
    """
    height, width = target_shape
    current_height, current_width = feature.shape
    
    # 填充或裁剪高度
    if current_height < height:
        pad_width = height - current_height
        feature = np.pad(feature, ((0, pad_width), (0, 0)), mode='constant')
    elif current_height > height:
        feature = feature[:height, :]
    
    # 填充或裁剪宽度
    if current_width < width:
        pad_width = width - current_width
        feature = np.pad(feature, ((0, 0), (0, pad_width)), mode='constant')
    elif current_width > width:
        feature = feature[:, :width]
    
    return feature


def process_dataset(source_dir, output_dir, max_samples=None):
    """
    处理整个数据集
    
    Args:
        source_dir: 源数据目录
        output_dir: 输出目录
        max_samples: 最大样本数量（用于测试）
    """
    # 创建输出目录结构
    output_path = Path(output_dir)
    images_dir = output_path / 'images'
    features_dir = output_path / 'features'
    
    # 创建子目录
    for label in ['covid', 'healthy']:
        (images_dir / label).mkdir(parents=True, exist_ok=True)
        for feat_type in ['mfcc', 'chroma', 'spectral_contrast', 'tonnetz']:
            (features_dir / feat_type / label).mkdir(parents=True, exist_ok=True)
    
    # 统计信息
    stats = {
        'total_samples': 0,
        'processed_samples': 0,
        'covid_samples': 0,
        'healthy_samples': 0,
        'failed_samples': 0
    }
    
    # 处理每个音频文件
    audio_files = list(Path(source_dir).glob('*.webm')) + list(Path(source_dir).glob('*.wav')) + list(Path(source_dir).glob('*.ogg'))
    
    if max_samples:
        audio_files = audio_files[:max_samples]
    
    logger.info(f"找到 {len(audio_files)} 个音频文件")
    
    for audio_file in tqdm(audio_files, desc="处理音频文件"):
        # 获取对应的JSON文件
        json_file = audio_file.with_suffix('.json')
        if not json_file.exists():
            stats['failed_samples'] += 1
            continue
        
        try:
            # 读取标签
            with open(json_file, 'r') as f:
                metadata = json.load(f)
            
            # 判断标签
            if metadata.get('status') == 'COVID-19' or metadata.get('covid_status') == 'positive':
                label = 'covid'
            else:
                label = 'healthy'
            
            stats['total_samples'] += 1
            if label == 'covid':
                stats['covid_samples'] += 1
            else:
                stats['healthy_samples'] += 1
            
            # 提取特征
            features = extract_audio_features(str(audio_file))
            if features is None:
                stats['failed_samples'] += 1
                continue
            
            # 生成样本ID
            sample_id = audio_file.stem
            
            # 保存频谱图图像
            spec_img_path = images_dir / label / f"{sample_id}.png"
            save_spectrogram_image(features['mel_spec'], str(spec_img_path))
            
            # 保存特征
            feature_configs = {
                'mfcc': (20, 500),
                'chroma': (12, 500),
                'spectral_contrast': (7, 500),
                'tonnetz': (6, 500)
            }
            
            for feat_type, target_shape in feature_configs.items():
                if feat_type in features:
                    # 填充或裁剪特征
                    processed_feature = pad_or_truncate_feature(features[feat_type], target_shape)
                    
                    # 保存特征
                    feat_path = features_dir / feat_type / label / f"{sample_id}.npy"
                    np.save(feat_path, processed_feature)
            
            stats['processed_samples'] += 1
            
        except Exception as e:
            logger.error(f"处理文件失败 {audio_file}: {str(e)}")
            stats['failed_samples'] += 1
            continue
    
    # 保存统计信息
    stats_path = output_path / 'dataset_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"数据集处理完成:")
    logger.info(f"  总样本数: {stats['total_samples']}")
    logger.info(f"  成功处理: {stats['processed_samples']}")
    logger.info(f"  COVID样本: {stats['covid_samples']}")
    logger.info(f"  健康样本: {stats['healthy_samples']}")
    logger.info(f"  失败样本: {stats['failed_samples']}")
    logger.info(f"  输出目录: {output_dir}")
    
    return stats


def create_dataset_splits(data_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    创建数据集分割文件
    
    Args:
        data_dir: 数据目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为1"
    
    data_path = Path(data_dir)
    images_dir = data_path / 'images'
    
    # 收集所有样本
    samples = []
    for label in ['covid', 'healthy']:
        label_dir = images_dir / label
        for img_file in label_dir.glob('*.png'):
            samples.append({
                'id': img_file.stem,
                'label': label,
                'img_path': str(img_file.relative_to(data_path))
            })
    
    # 随机打乱
    np.random.shuffle(samples)
    
    # 分割
    n_samples = len(samples)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]
    
    # 保存分割文件
    splits = {
        'train': train_samples,
        'val': val_samples,
        'test': test_samples
    }
    
    for split_name, split_samples in splits.items():
        split_file = data_path / f'{split_name}_split.json'
        with open(split_file, 'w') as f:
            json.dump(split_samples, f, indent=2)
    
    logger.info(f"数据集分割完成:")
    logger.info(f"  训练集: {len(train_samples)} 样本")
    logger.info(f"  验证集: {len(val_samples)} 样本")
    logger.info(f"  测试集: {len(test_samples)} 样本")


def main():
    parser = argparse.ArgumentParser(description='增强数据预处理')
    parser.add_argument('--source_dir', type=str, default='coughvid_20211012', 
                       help='源音频数据目录')
    parser.add_argument('--output_dir', type=str, default='CoughVID_Enhanced', 
                       help='输出目录')
    parser.add_argument('--max_samples', type=int, default=None, 
                       help='最大处理样本数（用于测试）')
    parser.add_argument('--create_splits', action='store_true', 
                       help='是否创建数据集分割')
    
    args = parser.parse_args()
    
    # 检查源目录
    if not os.path.exists(args.source_dir):
        logger.error(f"源目录不存在: {args.source_dir}")
        sys.exit(1)
    
    # 处理数据集
    stats = process_dataset(args.source_dir, args.output_dir, args.max_samples)
    
    # 创建数据集分割
    if args.create_splits:
        create_dataset_splits(args.output_dir)
    
    logger.info("数据预处理完成!")


if __name__ == "__main__":
    main()