import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix)
import logging
from typing import Dict, Tuple, Optional, List
import json
from pathlib import Path
import time
import wandb

from advanced_models import HighPerformanceTeacherModel, OptimizedStudentModel, count_parameters, get_model_size_mb

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AdvancedKnowledgeDistillation:
    """Advanced knowledge distillation with multiple loss types and optimization strategies"""
    
    def __init__(self, 
                 teacher_model: nn.Module,
                 student_model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 test_loader: Optional[DataLoader] = None,
                 device: torch.device = torch.device('cuda'),
                 save_dir: str = 'advanced_distillation_results',
                 use_wandb: bool = False):
        
        self.teacher_model = teacher_model.to(device)
        self.student_model = student_model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.use_wandb = use_wandb
        
        # Create save directory
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Freeze teacher model
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        # Advanced loss functions
        self.kd_loss = AdvancedKDLoss()
        self.feature_loss = FeatureMapLoss()
        self.attention_loss = AttentionMapLoss()
        self.relation_loss = RelationLoss()
        
        # Optimizers with different learning rates
        self.teacher_optimizer = torch.optim.AdamW(
            self.teacher_model.parameters(), 
            lr=1e-4, 
            weight_decay=1e-5
        )
        
        self.student_optimizer = torch.optim.AdamW(
            self.student_model.parameters(), 
            lr=3e-4, 
            weight_decay=1e-5
        )
        
        # Learning rate schedulers
        self.teacher_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.teacher_optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        
        self.student_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.student_optimizer, 
            max_lr=3e-4, 
            epochs=100, 
            steps_per_epoch=len(train_loader),
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        # Training history
        self.history = {
            'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [],
            'teacher_acc': [], 'student_acc': [], 'temperature': [], 'alpha': [],
            'kd_loss': [], 'feature_loss': [], 'attention_loss': [], 'relation_loss': [],
            'lr': [], 'teacher_lr': [], 'student_lr': []
        }
        
        # Best model tracking
        self.best_student_acc = 0.0
        self.best_teacher_acc = 0.0
        self.patience_counter = 0
        self.max_patience = 15
        
        # Initialize wandb if requested
        if self.use_wandb:
            wandb.init(project="tiny-resp-advanced-kd", config={
                "teacher_params": count_parameters(teacher_model),
                "student_params": count_parameters(student_model),
                "teacher_size_mb": get_model_size_mb(teacher_model),
                "student_size_mb": get_model_size_mb(student_model),
                "compression_ratio": count_parameters(teacher_model) / count_parameters(student_model)
            })
    
    def adaptive_curriculum_schedule(self, epoch: int, total_epochs: int) -> Dict[str, float]:
        """Adaptive curriculum learning schedule"""
        progress = epoch / total_epochs
        
        # Temperature scheduling: start high, gradually decrease
        temperature = 8.0 * np.exp(-2 * progress) + 1.0
        
        # Alpha scheduling: balance between hard and soft labels
        if progress < 0.3:
            alpha = 0.2  # Focus more on soft labels early
        elif progress < 0.7:
            alpha = 0.2 + 0.5 * ((progress - 0.3) / 0.4)  # Gradual transition
        else:
            alpha = 0.7 + 0.3 * ((progress - 0.7) / 0.3)  # Focus more on hard labels late
        
        # Loss weight scheduling
        if epoch < 10:
            feature_weight, attention_weight, relation_weight = 0.0, 0.0, 0.0
        elif epoch < 30:
            t = (epoch - 10) / 20
            feature_weight = 0.1 * t
            attention_weight = 0.05 * t
            relation_weight = 0.05 * t
        else:
            feature_weight = 0.1
            attention_weight = 0.05
            relation_weight = 0.05
        
        return {
            'temperature': temperature,
            'alpha': alpha,
            'feature_weight': feature_weight,
            'attention_weight': attention_weight,
            'relation_weight': relation_weight
        }
    
    def advanced_distillation_loss(self, 
                                 student_logits: torch.Tensor,
                                 teacher_logits: torch.Tensor,
                                 student_features: torch.Tensor,
                                 teacher_features: torch.Tensor,
                                 student_attention: torch.Tensor,
                                 teacher_attention: torch.Tensor,
                                 labels: torch.Tensor,
                                 schedule: Dict[str, float]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute advanced distillation loss"""
        
        # Knowledge distillation loss
        kd_loss, hard_loss, soft_loss = self.kd_loss(
            student_logits, teacher_logits, labels, 
            temperature=schedule['temperature'], 
            alpha=schedule['alpha']
        )
        
        total_loss = kd_loss
        loss_dict = {
            'kd_loss': kd_loss.item(),
            'hard_loss': hard_loss.item(),
            'soft_loss': soft_loss.item()
        }
        
        # Feature map loss
        if schedule['feature_weight'] > 0:
            feat_loss = self.feature_loss(student_features, teacher_features)
            total_loss += schedule['feature_weight'] * feat_loss
            loss_dict['feature_loss'] = feat_loss.item()
        
        # Attention map loss
        if schedule['attention_weight'] > 0:
            attn_loss = self.attention_loss(student_attention, teacher_attention)
            total_loss += schedule['attention_weight'] * attn_loss
            loss_dict['attention_loss'] = attn_loss.item()
        
        # Relation loss
        if schedule['relation_weight'] > 0:
            rel_loss = self.relation_loss(student_logits, teacher_logits)
            total_loss += schedule['relation_weight'] * rel_loss
            loss_dict['relation_loss'] = rel_loss.item()
        
        return total_loss, loss_dict
    
    def train_epoch(self, epoch: int, total_epochs: int) -> Tuple[float, float, Dict[str, float]]:
        """Train for one epoch with advanced techniques"""
        self.teacher_model.eval()
        self.student_model.train()
        
        total_loss = 0.0
        correct = 0
        total_samples = 0
        
        # Get schedule for this epoch
        schedule = self.adaptive_curriculum_schedule(epoch, total_epochs)
        
        # Accumulated losses for logging
        epoch_losses = {
            'kd_loss': [], 'feature_loss': [], 'attention_loss': [], 'relation_loss': []
        }
        
        # Mixed precision training
        scaler = torch.cuda.amp.GradScaler() if self.device.type == 'cuda' else None
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{total_epochs}")
        for batch_idx, ((imgs, audio_features), labels) in enumerate(pbar):
            imgs = imgs.to(self.device, non_blocking=True)
            audio_features = {k: v.to(self.device, non_blocking=True) for k, v in audio_features.items()}
            labels = labels.to(self.device, non_blocking=True).squeeze()
            
            # Zero gradients
            self.student_optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    # Teacher forward (no gradient)
                    with torch.no_grad():
                        teacher_outputs = self.teacher_model(imgs, audio_features)
                        teacher_features = self.teacher_model.get_features(imgs, audio_features)
                        teacher_attention = self.teacher_model.get_attention_maps(imgs, audio_features)
                    
                    # Student forward
                    student_outputs = self.student_model(imgs, audio_features)
                    student_features = self.student_model.get_features(imgs, audio_features)
                    
                    # Get attention maps (if student model supports it)
                    if hasattr(self.student_model, 'get_attention_maps'):
                        student_attention = self.student_model.get_attention_maps(imgs, audio_features)
                    else:
                        student_attention = torch.zeros_like(teacher_attention)
                    
                    # Compute loss
                    loss, loss_components = self.advanced_distillation_loss(
                        student_outputs, teacher_outputs,
                        student_features, teacher_features,
                        student_attention, teacher_attention,
                        labels, schedule
                    )
                
                # Backward pass with gradient scaling
                scaler.scale(loss).backward()
                
                # Gradient clipping
                scaler.unscale_(self.student_optimizer)
                torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), max_norm=1.0)
                
                scaler.step(self.student_optimizer)
                scaler.update()
            else:
                # CPU training without mixed precision
                with torch.no_grad():
                    teacher_outputs = self.teacher_model(imgs, audio_features)
                    teacher_features = self.teacher_model.get_features(imgs, audio_features)
                    teacher_attention = self.teacher_model.get_attention_maps(imgs, audio_features)
                
                student_outputs = self.student_model(imgs, audio_features)
                student_features = self.student_model.get_features(imgs, audio_features)
                
                if hasattr(self.student_model, 'get_attention_maps'):
                    student_attention = self.student_model.get_attention_maps(imgs, audio_features)
                else:
                    student_attention = torch.zeros_like(teacher_attention)
                
                loss, loss_components = self.advanced_distillation_loss(
                    student_outputs, teacher_outputs,
                    student_features, teacher_features,
                    student_attention, teacher_attention,
                    labels, schedule
                )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), max_norm=1.0)
                self.student_optimizer.step()
            
            # Update learning rate
            self.student_scheduler.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(student_outputs.data, 1)
            total_samples += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Accumulate losses
            for key, value in loss_components.items():
                if key in epoch_losses:
                    epoch_losses[key].append(value)
            
            # Update progress bar
            if batch_idx % 10 == 0:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*correct/total_samples:.2f}%',
                    'Temp': f'{schedule["temperature"]:.2f}',
                    'Alpha': f'{schedule["alpha"]:.3f}'
                })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100.0 * correct / total_samples
        
        # Average loss components
        avg_losses = {}
        for key, values in epoch_losses.items():
            if values:
                avg_losses[key] = np.mean(values)
        
        return avg_loss, accuracy, avg_losses
    
    def evaluate_model(self, model: nn.Module, dataloader: DataLoader) -> Tuple[float, Dict]:
        """Comprehensive model evaluation"""
        model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        total_loss = 0.0
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for (imgs, audio_features), labels in tqdm(dataloader, desc="Evaluating"):
                imgs = imgs.to(self.device, non_blocking=True)
                audio_features = {k: v.to(self.device, non_blocking=True) for k, v in audio_features.items()}
                labels = labels.to(self.device, non_blocking=True).squeeze()
                
                outputs = model(imgs, audio_features)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                
                probabilities = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        
        # AUC for binary classification
        if len(np.unique(all_labels)) == 2:
            auc = roc_auc_score(all_labels, all_probabilities[:, 1])
        else:
            auc = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'loss': total_loss / len(dataloader),
            'confusion_matrix': cm.tolist()
        }
        
        return accuracy, metrics
    
    def train(self, epochs: int = 100, save_best: bool = True, early_stopping: bool = True):
        """Complete training pipeline with advanced techniques"""
        logger.info("Starting advanced knowledge distillation training")
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Get schedule
            schedule = self.adaptive_curriculum_schedule(epoch, epochs)
            
            # Train teacher model for first few epochs
            if epoch < 5:
                teacher_loss, teacher_acc = self.train_teacher_epoch()
                self.teacher_scheduler.step()
            
            # Train student model
            train_loss, train_acc, loss_components = self.train_epoch(epoch, epochs)
            
            # Evaluate models
            teacher_val_acc, teacher_metrics = self.evaluate_model(self.teacher_model, self.val_loader)
            student_val_acc, student_metrics = self.evaluate_model(self.student_model, self.val_loader)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(student_metrics['loss'])
            self.history['val_acc'].append(student_val_acc)
            self.history['teacher_acc'].append(teacher_val_acc)
            self.history['student_acc'].append(student_val_acc)
            self.history['temperature'].append(schedule['temperature'])
            self.history['alpha'].append(schedule['alpha'])
            self.history['lr'].append(self.student_optimizer.param_groups[0]['lr'])
            
            # Add loss components to history
            for key, value in loss_components.items():
                if key in self.history:
                    self.history[key].append(value)
            
            # Logging
            epoch_time = time.time() - epoch_start_time
            logger.info(f"Epoch {epoch+1}/{epochs} ({epoch_time:.1f}s)")
            logger.info(f"  Temperature: {schedule['temperature']:.2f}, Alpha: {schedule['alpha']:.3f}")
            logger.info(f"  Student - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            logger.info(f"  Student - Val Acc: {student_val_acc:.2f}%, F1: {student_metrics['f1_score']:.3f}")
            logger.info(f"  Teacher - Val Acc: {teacher_val_acc:.2f}%")
            
            if loss_components:
                logger.info(f"  Losses: {', '.join([f'{k}: {v:.4f}' for k, v in loss_components.items()])}")
            
            # Save best models
            if save_best:
                if student_val_acc > self.best_student_acc:
                    self.best_student_acc = student_val_acc
                    self.save_best_model('student', epoch, student_metrics)
                    logger.info(f"  New best student model: {self.best_student_acc:.2f}%")
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                if teacher_val_acc > self.best_teacher_acc:
                    self.best_teacher_acc = teacher_val_acc
                    self.save_best_model('teacher', epoch, teacher_metrics)
                    logger.info(f"  New best teacher model: {self.best_teacher_acc:.2f}%")
            
            # Log to wandb
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'train_acc': train_acc,
                    'student_val_acc': student_val_acc,
                    'teacher_val_acc': teacher_val_acc,
                    'temperature': schedule['temperature'],
                    'alpha': schedule['alpha'],
                    'learning_rate': self.student_optimizer.param_groups[0]['lr'],
                    **loss_components,
                    **{f'student_{k}': v for k, v in student_metrics.items() if isinstance(v, (int, float))},
                    **{f'teacher_{k}': v for k, v in teacher_metrics.items() if isinstance(v, (int, float))}
                })
            
            # Early stopping
            if early_stopping and self.patience_counter >= self.max_patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
            
            # Save checkpoint
            if (epoch + 1) % 20 == 0:
                self.save_checkpoint(epoch, student_metrics, teacher_metrics)
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.1f} seconds")
        
        # Final evaluation on test set
        if self.test_loader is not None:
            logger.info("Final evaluation on test set...")
            self.final_evaluation()
        
        # Save results
        self.save_training_results()
        self.plot_comprehensive_results()
        
        return self.history
    
    def train_teacher_epoch(self) -> Tuple[float, float]:
        """Train teacher model for a few epochs"""
        self.teacher_model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        criterion = nn.CrossEntropyLoss()
        
        for (imgs, audio_features), labels in self.train_loader:
            imgs = imgs.to(self.device, non_blocking=True)
            audio_features = {k: v.to(self.device, non_blocking=True) for k, v in audio_features.items()}
            labels = labels.to(self.device, non_blocking=True).squeeze()
            
            self.teacher_optimizer.zero_grad()
            outputs = self.teacher_model(imgs, audio_features)
            loss = criterion(outputs, labels)
            
            loss.backward()
            self.teacher_optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def final_evaluation(self):
        """Final comprehensive evaluation"""
        if self.test_loader is None:
            return
        
        # Load best models
        student_path = self.save_dir / 'best_student_model.pth'
        teacher_path = self.save_dir / 'best_teacher_model.pth'
        
        if student_path.exists():
            checkpoint = torch.load(student_path, map_location=self.device)
            self.student_model.load_state_dict(checkpoint['model_state_dict'])
        
        if teacher_path.exists():
            checkpoint = torch.load(teacher_path, map_location=self.device)
            self.teacher_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Evaluate on test set
        student_acc, student_metrics = self.evaluate_model(self.student_model, self.test_loader)
        teacher_acc, teacher_metrics = self.evaluate_model(self.teacher_model, self.test_loader)
        
        logger.info("=== Final Test Results ===")
        logger.info(f"Student Model - Acc: {student_acc:.2f}%, F1: {student_metrics['f1_score']:.3f}, AUC: {student_metrics['auc']:.3f}")
        logger.info(f"Teacher Model - Acc: {teacher_acc:.2f}%, F1: {teacher_metrics['f1_score']:.3f}, AUC: {teacher_metrics['auc']:.3f}")
        
        # Save test results
        test_results = {
            'student_metrics': student_metrics,
            'teacher_metrics': teacher_metrics,
            'performance_retention': student_acc / teacher_acc
        }
        
        with open(self.save_dir / 'test_results.json', 'w') as f:
            json.dump(test_results, f, indent=2)
    
    def save_best_model(self, model_type: str, epoch: int, metrics: Dict):
        """Save best model checkpoint"""
        if model_type == 'student':
            model = self.student_model
            filename = 'best_student_model.pth'
        else:
            model = self.teacher_model
            filename = 'best_teacher_model.pth'
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'metrics': metrics,
            'history': self.history
        }, self.save_dir / filename)
    
    def save_checkpoint(self, epoch: int, student_metrics: Dict, teacher_metrics: Dict):
        """Save training checkpoint"""
        torch.save({
            'epoch': epoch,
            'student_state_dict': self.student_model.state_dict(),
            'teacher_state_dict': self.teacher_model.state_dict(),
            'student_optimizer_state_dict': self.student_optimizer.state_dict(),
            'teacher_optimizer_state_dict': self.teacher_optimizer.state_dict(),
            'student_scheduler_state_dict': self.student_scheduler.state_dict(),
            'teacher_scheduler_state_dict': self.teacher_scheduler.state_dict(),
            'student_metrics': student_metrics,
            'teacher_metrics': teacher_metrics,
            'history': self.history,
            'best_student_acc': self.best_student_acc,
            'best_teacher_acc': self.best_teacher_acc
        }, self.save_dir / f'checkpoint_epoch_{epoch+1}.pth')
    
    def save_training_results(self):
        """Save comprehensive training results"""
        # Save training history
        with open(self.save_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        # Save model summary
        model_summary = {
            'teacher_params': count_parameters(self.teacher_model),
            'student_params': count_parameters(self.student_model),
            'teacher_size_mb': get_model_size_mb(self.teacher_model),
            'student_size_mb': get_model_size_mb(self.student_model),
            'compression_ratio': count_parameters(self.teacher_model) / count_parameters(self.student_model),
            'best_student_acc': self.best_student_acc,
            'best_teacher_acc': self.best_teacher_acc,
            'performance_retention': self.best_student_acc / self.best_teacher_acc if self.best_teacher_acc > 0 else 0
        }
        
        with open(self.save_dir / 'model_summary.json', 'w') as f:
            json.dump(model_summary, f, indent=2)
    
    def plot_comprehensive_results(self):
        """Create comprehensive visualization of training results"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        
        # Accuracy curves
        axes[0, 0].plot(self.history['train_acc'], label='Train Acc', alpha=0.7)
        axes[0, 0].plot(self.history['val_acc'], label='Student Val Acc', linewidth=2)
        axes[0, 0].plot(self.history['teacher_acc'], label='Teacher Val Acc', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy (%)')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Loss curves
        axes[0, 1].plot(self.history['train_loss'], label='Train Loss', alpha=0.7)
        axes[0, 1].plot(self.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Training Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Temperature schedule
        axes[0, 2].plot(self.history['temperature'], label='Temperature', linewidth=2)
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Temperature')
        axes[0, 2].set_title('Temperature Schedule')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Alpha schedule
        axes[1, 0].plot(self.history['alpha'], label='Alpha', linewidth=2, color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Alpha')
        axes[1, 0].set_title('Alpha Schedule (Hard/Soft Label Balance)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate schedule
        axes[1, 1].plot(self.history['lr'], label='Student LR', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Performance gap
        performance_gap = [t - s for t, s in zip(self.history['teacher_acc'], self.history['student_acc'])]
        axes[1, 2].plot(performance_gap, label='Performance Gap', linewidth=2, color='red')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Gap (%)')
        axes[1, 2].set_title('Teacher-Student Performance Gap')
        axes[1, 2].grid(True, alpha=0.3)
        
        # Loss components
        if 'kd_loss' in self.history and self.history['kd_loss']:
            axes[2, 0].plot(self.history['kd_loss'], label='KD Loss', linewidth=2)
            if 'feature_loss' in self.history:
                axes[2, 0].plot(self.history['feature_loss'], label='Feature Loss', alpha=0.7)
            if 'attention_loss' in self.history:
                axes[2, 0].plot(self.history['attention_loss'], label='Attention Loss', alpha=0.7)
            axes[2, 0].set_xlabel('Epoch')
            axes[2, 0].set_ylabel('Loss')
            axes[2, 0].set_title('Distillation Loss Components')
            axes[2, 0].legend()
            axes[2, 0].grid(True, alpha=0.3)
        
        # Model comparison (final performance)
        final_student_acc = self.history['student_acc'][-1] if self.history['student_acc'] else 0
        final_teacher_acc = self.history['teacher_acc'][-1] if self.history['teacher_acc'] else 0
        
        models = ['Teacher', 'Student']
        accuracies = [final_teacher_acc, final_student_acc]
        colors = ['#2E86AB', '#A23B72']
        
        bars = axes[2, 1].bar(models, accuracies, color=colors, alpha=0.8)
        axes[2, 1].set_ylabel('Accuracy (%)')
        axes[2, 1].set_title('Final Model Comparison')
        axes[2, 1].set_ylim(0, 100)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            axes[2, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                           f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # Performance retention
        retention = final_student_acc / final_teacher_acc if final_teacher_acc > 0 else 0
        axes[2, 2].bar(['Performance\nRetention'], [retention * 100], color='#F18F01', alpha=0.8)
        axes[2, 2].set_ylabel('Retention (%)')
        axes[2, 2].set_title('Knowledge Retention')
        axes[2, 2].set_ylim(0, 100)
        axes[2, 2].text(0, retention * 100 + 2, f'{retention*100:.1f}%', 
                       ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.save_dir / 'comprehensive_results.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create confusion matrix heatmap if test results exist
        test_results_path = self.save_dir / 'test_results.json'
        if test_results_path.exists():
            with open(test_results_path, 'r') as f:
                test_results = json.load(f)
            
            if 'student_metrics' in test_results and 'confusion_matrix' in test_results['student_metrics']:
                cm = np.array(test_results['student_metrics']['confusion_matrix'])
                
                plt.figure(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=['Healthy', 'COVID'], 
                           yticklabels=['Healthy', 'COVID'])
                plt.title('Student Model Confusion Matrix (Test Set)')
                plt.ylabel('True Label')
                plt.xlabel('Predicted Label')
                plt.savefig(self.save_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
                plt.close()


class AdvancedKDLoss(nn.Module):
    """Advanced knowledge distillation loss with multiple strategies"""
    
    def __init__(self):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, 
                labels: torch.Tensor, temperature: float = 4.0, alpha: float = 0.7) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        
        # Hard label loss
        hard_loss = self.ce_loss(student_logits, labels)
        
        # Soft label loss
        soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
        soft_student = F.log_softmax(student_logits / temperature, dim=1)
        soft_loss = self.kl_loss(soft_student, soft_teacher) * (temperature ** 2)
        
        # Combined loss
        total_loss = alpha * hard_loss + (1 - alpha) * soft_loss
        
        return total_loss, hard_loss, soft_loss


class FeatureMapLoss(nn.Module):
    """Feature map distillation loss"""
    
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.cosine_loss = nn.CosineEmbeddingLoss()
    
    def forward(self, student_features: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
        # Combine MSE and cosine similarity losses
        mse_loss = self.mse_loss(student_features, teacher_features)
        
        # Cosine similarity loss
        target = torch.ones(student_features.size(0), device=student_features.device)
        cosine_loss = self.cosine_loss(student_features, teacher_features, target)
        
        return mse_loss + 0.1 * cosine_loss


class AttentionMapLoss(nn.Module):
    """Attention map distillation loss"""
    
    def __init__(self):
        super().__init__()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_attention: torch.Tensor, teacher_attention: torch.Tensor) -> torch.Tensor:
        # Normalize attention maps
        student_attn_norm = F.softmax(student_attention.view(student_attention.size(0), -1), dim=1)
        teacher_attn_norm = F.softmax(teacher_attention.view(teacher_attention.size(0), -1), dim=1)
        
        # KL divergence loss
        loss = self.kl_loss(torch.log(student_attn_norm + 1e-8), teacher_attn_norm)
        
        return loss


class RelationLoss(nn.Module):
    """Relation-based knowledge distillation loss"""
    
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        # Compute relation matrices (pairwise similarities)
        student_sim = torch.matmul(F.softmax(student_logits, dim=1), F.softmax(student_logits, dim=1).t())
        teacher_sim = torch.matmul(F.softmax(teacher_logits, dim=1), F.softmax(teacher_logits, dim=1).t())
        
        # MSE loss between relation matrices
        loss = self.mse_loss(student_sim, teacher_sim)
        
        return loss


def main():
    """Main training function"""
    # Configuration
    config = {
        'data_dir': 'CoughVID_Enhanced',
        'batch_size': 32,
        'num_workers': 4,
        'epochs': 100,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'advanced_distillation_results',
        'use_wandb': False
    }
    
    logger.info(f"Starting advanced knowledge distillation on {config['device']}")
    
    # Create data loaders (you'll need to implement this based on your dataset)
    # train_loader, val_loader, test_loader = create_data_loaders(config)
    
    # Create models
    teacher_model = HighPerformanceTeacherModel(
        num_classes=2,
        img_backbone='efficientnet_b4',
        audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
    )
    
    student_model = OptimizedStudentModel(
        num_classes=2,
        img_backbone='mobilenet_v3_large',
        audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
    )
    
    # Log model information
    logger.info(f"Teacher model: {count_parameters(teacher_model):,} parameters, {get_model_size_mb(teacher_model):.1f} MB")
    logger.info(f"Student model: {count_parameters(student_model):,} parameters, {get_model_size_mb(student_model):.1f} MB")
    logger.info(f"Compression ratio: {count_parameters(teacher_model) / count_parameters(student_model):.2f}x")
    
    # Create trainer
    trainer = AdvancedKnowledgeDistillation(
        teacher_model=teacher_model,
        student_model=student_model,
        train_loader=None,  # Add your train_loader
        val_loader=None,    # Add your val_loader
        test_loader=None,   # Add your test_loader
        device=torch.device(config['device']),
        save_dir=config['save_dir'],
        use_wandb=config['use_wandb']
    )
    
    # Start training
    history = trainer.train(epochs=config['epochs'])
    
    logger.info("Advanced knowledge distillation completed successfully!")


if __name__ == "__main__":
    main()