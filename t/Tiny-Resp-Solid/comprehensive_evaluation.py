import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report, precision_recall_curve,
                           roc_curve, average_precision_score)
import pandas as pd
import time
from typing import Dict, List, Tuple, Optional, Any
import json
from pathlib import Path
import logging
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation and benchmarking framework"""
    
    def __init__(self, 
                 models: Dict[str, nn.Module],
                 device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
        """
        Initialize evaluator
        
        Args:
            models: Dictionary of model names to model instances
            device: Device for evaluation
        """
        self.models = {name: model.to(device) for name, model in models.items()}
        self.device = device
        self.evaluation_results = {}
        self.benchmark_results = {}
        
    def comprehensive_evaluation(self, 
                                test_loader: DataLoader,
                                class_names: List[str] = ['Healthy', 'COVID-19'],
                                save_dir: str = 'evaluation_results') -> Dict:
        """
        Perform comprehensive evaluation of all models
        
        Args:
            test_loader: Test data loader
            class_names: Names of classes
            save_dir: Directory to save results
        
        Returns:
            Comprehensive evaluation results
        """
        logger.info("Starting comprehensive model evaluation")
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        for model_name, model in self.models.items():
            logger.info(f"Evaluating model: {model_name}")
            
            # Basic metrics
            metrics = self.evaluate_model_basic(model, test_loader, class_names)
            
            # Detailed analysis
            detailed_metrics = self.detailed_model_analysis(model, test_loader, class_names)
            
            # Error analysis
            error_analysis = self.error_analysis(model, test_loader, class_names)
            
            # Confidence analysis
            confidence_analysis = self.confidence_analysis(model, test_loader)
            
            # Robustness analysis
            robustness_metrics = self.robustness_analysis(model, test_loader)
            
            # Combine all results
            self.evaluation_results[model_name] = {
                'basic_metrics': metrics,
                'detailed_metrics': detailed_metrics,
                'error_analysis': error_analysis,
                'confidence_analysis': confidence_analysis,
                'robustness': robustness_metrics
            }
            
            # Save individual model results
            self.save_model_results(model_name, save_path)
        
        # Comparative analysis
        comparative_results = self.comparative_analysis()
        self.evaluation_results['comparative'] = comparative_results
        
        # Generate comprehensive report
        self.generate_evaluation_report(save_path)
        
        # Create visualizations
        self.create_evaluation_visualizations(save_path)
        
        logger.info("Comprehensive evaluation completed")
        
        return self.evaluation_results
    
    def evaluate_model_basic(self, 
                           model: nn.Module, 
                           test_loader: DataLoader, 
                           class_names: List[str]) -> Dict:
        """Basic model evaluation with standard metrics"""
        model.eval()
        
        all_predictions = []
        all_probabilities = []
        all_labels = []
        all_features = []
        
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for (imgs, audio_features), labels in tqdm(test_loader, desc="Basic evaluation"):
                imgs = imgs.to(self.device, non_blocking=True)
                audio_features = {k: v.to(self.device, non_blocking=True) for k, v in audio_features.items()}
                labels = labels.to(self.device, non_blocking=True).squeeze()
                
                # Forward pass
                outputs = model(imgs, audio_features)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                
                # Get predictions and probabilities
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                # Store results
                all_predictions.extend(predicted.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Store features if available
                if hasattr(model, 'get_features'):
                    features = model.get_features(imgs, audio_features)
                    all_features.extend(features.cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_probabilities = np.array(all_probabilities)
        all_labels = np.array(all_labels)
        all_features = np.array(all_features) if all_features else None
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        
        # Class-specific metrics
        precision_per_class = precision_score(all_labels, all_predictions, average=None, zero_division=0)
        recall_per_class = recall_score(all_labels, all_predictions, average=None, zero_division=0)
        f1_per_class = f1_score(all_labels, all_predictions, average=None, zero_division=0)
        
        # AUC for binary classification
        if len(np.unique(all_labels)) == 2:
            auc = roc_auc_score(all_labels, all_probabilities[:, 1])
            average_precision = average_precision_score(all_labels, all_probabilities[:, 1])
        else:
            auc = 0.0
            average_precision = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # Classification report
        class_report = classification_report(all_labels, all_predictions, 
                                          target_names=class_names, 
                                          output_dict=True, zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'average_precision': average_precision,
            'loss': total_loss / len(test_loader),
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'per_class_metrics': {
                'precision': precision_per_class.tolist(),
                'recall': recall_per_class.tolist(),
                'f1_score': f1_per_class.tolist()
            },
            'predictions': all_predictions.tolist(),
            'probabilities': all_probabilities.tolist(),
            'labels': all_labels.tolist()
        }
        
        if all_features is not None:
            metrics['feature_statistics'] = {
                'mean': np.mean(all_features, axis=0).tolist(),
                'std': np.std(all_features, axis=0).tolist()
            }
        
        return metrics
    
    def detailed_model_analysis(self, 
                              model: nn.Module, 
                              test_loader: DataLoader, 
                              class_names: List[str]) -> Dict:
        """Detailed analysis including calibration, discrimination, etc."""
        model.eval()
        
        all_probabilities = []
        all_labels = []
        all_confidences = []
        
        with torch.no_grad():
            for (imgs, audio_features), labels in test_loader:
                imgs = imgs.to(self.device)
                audio_features = {k: v.to(self.device) for k, v in audio_features.items()}
                labels = labels.to(self.device).squeeze()
                
                outputs = model(imgs, audio_features)
                probabilities = torch.softmax(outputs, dim=1)
                confidences, predicted = torch.max(probabilities, dim=1)
                
                all_probabilities.extend(probabilities.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())
        
        all_probabilities = np.array(all_probabilities)
        all_labels = np.array(all_labels)
        all_confidences = np.array(all_confidences)
        
        # Expected Calibration Error (ECE)
        ece = self.calculate_ece(all_probabilities, all_labels, n_bins=10)
        
        # Brier score
        brier_score = self.calculate_brier_score(all_probabilities, all_labels)
        
        # Discrimination metrics
        if len(np.unique(all_labels)) == 2:
            # Youden's J statistic
            fpr, tpr, thresholds = roc_curve(all_labels, all_probabilities[:, 1])
            youden_j = tpr - fpr
            optimal_threshold_idx = np.argmax(youden_j)
            optimal_threshold = thresholds[optimal_threshold_idx]
            
            # Sensitivity and specificity at optimal threshold
            optimal_predictions = (all_probabilities[:, 1] >= optimal_threshold).astype(int)
            sensitivity = recall_score(all_labels, optimal_predictions)
            specificity = recall_score(all_labels, optimal_predictions, pos_label=0)
            
            discrimination_metrics = {
                'youden_j': float(np.max(youden_j)),
                'optimal_threshold': float(optimal_threshold),
                'sensitivity_at_optimal': float(sensitivity),
                'specificity_at_optimal': float(specificity)
            }
        else:
            discrimination_metrics = {}
        
        # Confidence analysis
        confidence_metrics = {
            'mean_confidence': float(np.mean(all_confidences)),
            'confidence_std': float(np.std(all_confidences)),
            'confidence_accuracy_correlation': float(np.corrcoef(all_confidences, 
                                                               (all_probabilities.argmax(axis=1) == all_labels).astype(float))[0, 1])
        }
        
        return {
            'calibration': {
                'expected_calibration_error': ece,
                'brier_score': brier_score
            },
            'discrimination': discrimination_metrics,
            'confidence': confidence_metrics
        }
    
    def error_analysis(self, 
                      model: nn.Module, 
                      test_loader: DataLoader, 
                      class_names: List[str]) -> Dict:
        """Analyze model errors in detail"""
        model.eval()
        
        error_samples = []
        correct_samples = []
        
        with torch.no_grad():
            for batch_idx, ((imgs, audio_features), labels) in enumerate(test_loader):
                imgs = imgs.to(self.device)
                audio_features = {k: v.to(self.device) for k, v in audio_features.items()}
                labels = labels.to(self.device).squeeze()
                
                outputs = model(imgs, audio_features)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                for i in range(len(labels)):
                    sample_info = {
                        'batch_idx': batch_idx,
                        'sample_idx': i,
                        'true_label': int(labels[i].cpu()),
                        'predicted_label': int(predicted[i].cpu()),
                        'confidence': float(probabilities[i].max().cpu()),
                        'probabilities': probabilities[i].cpu().numpy().tolist()
                    }
                    
                    if predicted[i] != labels[i]:
                        error_samples.append(sample_info)
                    else:
                        correct_samples.append(sample_info)
        
        # Analyze error patterns
        error_analysis = {
            'total_errors': len(error_samples),
            'total_correct': len(correct_samples),
            'error_rate': len(error_samples) / (len(error_samples) + len(correct_samples)),
            'error_samples': error_samples[:50],  # Save first 50 errors
            'correct_samples': correct_samples[:50]  # Save first 50 correct
        }
        
        # Error patterns by class
        if error_samples:
            error_by_true_class = {}
            error_by_predicted_class = {}
            
            for error in error_samples:
                true_class = error['true_label']
                pred_class = error['predicted_label']
                
                if true_class not in error_by_true_class:
                    error_by_true_class[true_class] = []
                error_by_true_class[true_class].append(error)
                
                if pred_class not in error_by_predicted_class:
                    error_by_predicted_class[pred_class] = []
                error_by_predicted_class[pred_class].append(error)
            
            error_analysis['error_by_true_class'] = {
                class_names[k]: len(v) for k, v in error_by_true_class.items()
            }
            error_analysis['error_by_predicted_class'] = {
                class_names[k]: len(v) for k, v in error_by_predicted_class.items()
            }
        
        return error_analysis
    
    def confidence_analysis(self, 
                           model: nn.Module, 
                           test_loader: DataLoader) -> Dict:
        """Analyze model confidence patterns"""
        model.eval()
        
        confidences_by_correctness = {0: [], 1: []}  # 0: incorrect, 1: correct
        all_confidences = []
        
        with torch.no_grad():
            for (imgs, audio_features), labels in test_loader:
                imgs = imgs.to(self.device)
                audio_features = {k: v.to(self.device) for k, v in audio_features.items()}
                labels = labels.to(self.device).squeeze()
                
                outputs = model(imgs, audio_features)
                probabilities = torch.softmax(outputs, dim=1)
                confidences, predicted = torch.max(probabilities, dim=1)
                
                for i in range(len(labels)):
                    confidence = float(confidences[i].cpu())
                    is_correct = int(predicted[i] == labels[i])
                    
                    confidences_by_correctness[is_correct].append(confidence)
                    all_confidences.append(confidence)
        
        # Calculate statistics
        correct_confidences = confidences_by_correctness[1]
        incorrect_confidences = confidences_by_correctness[0]
        
        analysis = {
            'overall': {
                'mean_confidence': float(np.mean(all_confidences)),
                'std_confidence': float(np.std(all_confidences)),
                'median_confidence': float(np.median(all_confidences)),
                'min_confidence': float(np.min(all_confidences)),
                'max_confidence': float(np.max(all_confidences))
            },
            'correct_predictions': {
                'count': len(correct_confidences),
                'mean_confidence': float(np.mean(correct_confidences)) if correct_confidences else 0,
                'std_confidence': float(np.std(correct_confidences)) if correct_confidences else 0,
                'median_confidence': float(np.median(correct_confidences)) if correct_confidences else 0
            },
            'incorrect_predictions': {
                'count': len(incorrect_confidences),
                'mean_confidence': float(np.mean(incorrect_confidences)) if incorrect_confidences else 0,
                'std_confidence': float(np.std(incorrect_confidences)) if incorrect_confidences else 0,
                'median_confidence': float(np.median(incorrect_confidences)) if incorrect_confidences else 0
            }
        }
        
        # Confidence calibration
        if correct_confidences and incorrect_confidences:
            # Overconfidence ratio
            overconfidence_ratio = np.mean(incorrect_confidences) / np.mean(correct_confidences)
            analysis['overconfidence_ratio'] = float(overconfidence_ratio)
        
        return analysis
    
    def robustness_analysis(self, 
                           model: nn.Module, 
                           test_loader: DataLoader) -> Dict:
        """Test model robustness with various perturbations"""
        model.eval()
        
        # Original accuracy
        original_metrics = self.evaluate_model_basic(model, test_loader, ['Healthy', 'COVID-19'])
        original_acc = original_metrics['accuracy']
        
        robustness_results = {
            'original_accuracy': original_acc,
            'perturbation_tests': {}
        }
        
        # Test with different perturbations
        perturbations = [
            ('gaussian_noise', self._add_gaussian_noise),
            ('dropout_perturbation', self._apply_dropout_perturbation),
            ('time_shift', self._apply_time_shift)
        ]
        
        for pert_name, pert_func in perturbations:
            try:
                perturbed_acc = self._test_perturbation_robustness(model, test_loader, pert_func)
                accuracy_drop = original_acc - perturbed_acc
                
                robustness_results['perturbation_tests'][pert_name] = {
                    'perturbed_accuracy': perturbed_acc,
                    'accuracy_drop': accuracy_drop,
                    'robustness_score': 1 - (accuracy_drop / original_acc) if original_acc > 0 else 0
                }
            except Exception as e:
                logger.warning(f"Robustness test {pert_name} failed: {str(e)}")
                robustness_results['perturbation_tests'][pert_name] = {'error': str(e)}
        
        return robustness_results
    
    def benchmark_models(self, 
                        test_loader: DataLoader,
                        num_runs: int = 100) -> Dict:
        """Benchmark model performance metrics"""
        logger.info("Starting model benchmarking")
        
        for model_name, model in self.models.items():
            logger.info(f"Benchmarking model: {model_name}")
            
            # Performance benchmarking
            perf_metrics = self._benchmark_performance(model, test_loader, num_runs)
            
            # Memory usage benchmarking
            memory_metrics = self._benchmark_memory_usage(model, test_loader)
            
            # Model size metrics
            size_metrics = self._benchmark_model_size(model)
            
            self.benchmark_results[model_name] = {
                'performance': perf_metrics,
                'memory': memory_metrics,
                'size': size_metrics
            }
        
        return self.benchmark_results
    
    def _benchmark_performance(self, 
                              model: nn.Module, 
                              test_loader: DataLoader, 
                              num_runs: int) -> Dict:
        """Benchmark inference performance"""
        model.eval()
        
        # Warm up
        for (imgs, audio_features), _ in test_loader:
            imgs = imgs.to(self.device)
            audio_features = {k: v.to(self.device) for k, v in audio_features.items()}
            with torch.no_grad():
                _ = model(imgs, audio_features)
            break
        
        # Measure inference times
        inference_times = []
        batch_sizes = []
        
        with torch.no_grad():
            for (imgs, audio_features), _ in test_loader:
                if len(inference_times) >= num_runs:
                    break
                
                imgs = imgs.to(self.device)
                audio_features = {k: v.to(self.device) for k, v in audio_features.items()}
                
                # Synchronize CUDA if available
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start_time = time.time()
                outputs = model(imgs, audio_features)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                end_time = time.time()
                
                inference_times.append(end_time - start_time)
                batch_sizes.append(imgs.size(0))
        
        inference_times = np.array(inference_times)
        batch_sizes = np.array(batch_sizes)
        
        # Calculate metrics
        avg_inference_time = np.mean(inference_times)
        std_inference_time = np.std(inference_times)
        throughput = np.sum(batch_sizes) / np.sum(inference_times)
        
        return {
            'avg_inference_time_ms': avg_inference_time * 1000,
            'std_inference_time_ms': std_inference_time * 1000,
            'median_inference_time_ms': np.median(inference_times) * 1000,
            'p95_inference_time_ms': np.percentile(inference_times, 95) * 1000,
            'throughput_samples_per_sec': throughput,
            'throughput_batches_per_sec': len(inference_times) / np.sum(inference_times),
            'avg_batch_size': np.mean(batch_sizes)
        }
    
    def _benchmark_memory_usage(self, model: nn.Module, test_loader: DataLoader) -> Dict:
        """Benchmark memory usage"""
        model.eval()
        
        if self.device.type != 'cuda':
            return {'error': 'Memory benchmarking only available on CUDA'}
        
        # Reset memory stats
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        
        initial_memory = torch.cuda.memory_allocated()
        
        # Measure memory during inference
        peak_memory_usage = []
        
        with torch.no_grad():
            for (imgs, audio_features), _ in test_loader:
                if len(peak_memory_usage) >= 10:  # Sample 10 batches
                    break
                
                imgs = imgs.to(self.device)
                audio_features = {k: v.to(self.device) for k, v in audio_features.items()}
                
                batch_initial = torch.cuda.memory_allocated()
                outputs = model(imgs, audio_features)
                batch_peak = torch.cuda.max_memory_allocated()
                
                peak_memory_usage.append(batch_peak - batch_initial)
                
                # Clear intermediate results
                del outputs
                torch.cuda.empty_cache()
        
        return {
            'initial_memory_mb': initial_memory / 1024 / 1024,
            'peak_memory_mb': torch.cuda.max_memory_allocated() / 1024 / 1024,
            'avg_batch_memory_mb': np.mean(peak_memory_usage) / 1024 / 1024,
            'max_batch_memory_mb': np.max(peak_memory_usage) / 1024 / 1024
        }
    
    def _benchmark_model_size(self, model: nn.Module) -> Dict:
        """Benchmark model size metrics"""
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Calculate model size
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        total_size_mb = (param_size + buffer_size) / 1024 / 1024
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params,
            'model_size_mb': total_size_mb,
            'parameter_size_mb': param_size / 1024 / 1024,
            'buffer_size_mb': buffer_size / 1024 / 1024
        }
    
    def comparative_analysis(self) -> Dict:
        """Perform comparative analysis between models"""
        if len(self.evaluation_results) < 2:
            return {'error': 'Need at least 2 models for comparison'}
        
        comparison = {
            'model_rankings': {},
            'performance_differences': {},
            'statistical_tests': {}
        }
        
        # Extract model names (excluding 'comparative')
        model_names = [name for name in self.evaluation_results.keys() if name != 'comparative']
        
        # Rank models by different metrics
        metrics_to_rank = ['accuracy', 'f1_score', 'auc', 'precision', 'recall']
        
        for metric in metrics_to_rank:
            rankings = []
            for model_name in model_names:
                value = self.evaluation_results[model_name]['basic_metrics'].get(metric, 0)
                rankings.append((model_name, value))
            
            rankings.sort(key=lambda x: x[1], reverse=True)
            comparison['model_rankings'][metric] = rankings
        
        # Calculate performance differences
        for metric in metrics_to_rank:
            best_model = comparison['model_rankings'][metric][0][0]
            best_value = comparison['model_rankings'][metric][0][1]
            
            differences = {}
            for model_name in model_names:
                if model_name != best_model:
                    value = self.evaluation_results[model_name]['basic_metrics'].get(metric, 0)
                    difference = best_value - value
                    relative_diff = (difference / best_value * 100) if best_value > 0 else 0
                    differences[model_name] = {
                        'absolute_difference': difference,
                        'relative_difference_percent': relative_diff
                    }
            
            comparison['performance_differences'][metric] = differences
        
        return comparison
    
    def calculate_ece(self, probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error"""
        confidences = np.max(probabilities, axis=1)
        predictions = np.argmax(probabilities, axis=1)
        accuracies = (predictions == labels).astype(float)
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = accuracies[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def calculate_brier_score(self, probabilities: np.ndarray, labels: np.ndarray) -> float:
        """Calculate Brier score for calibration"""
        if len(np.unique(labels)) != 2:
            return 0.0
        
        # For binary classification, use probability of positive class
        pos_class_probs = probabilities[:, 1]
        brier = np.mean((pos_class_probs - labels) ** 2)
        return brier
    
    def _test_perturbation_robustness(self, 
                                    model: nn.Module, 
                                    test_loader: DataLoader, 
                                    perturbation_func) -> float:
        """Test model robustness against perturbations"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for (imgs, audio_features), labels in test_loader:
                imgs = imgs.to(self.device)
                audio_features = {k: v.to(self.device) for k, v in audio_features.items()}
                labels = labels.to(self.device).squeeze()
                
                # Apply perturbation
                perturbed_imgs, perturbed_audio = perturbation_func(imgs, audio_features)
                
                outputs = model(perturbed_imgs, perturbed_audio)
                _, predicted = torch.max(outputs.data, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Test on subset for speed
                if total >= 500:
                    break
        
        return 100 * correct / total
    
    def _add_gaussian_noise(self, imgs: torch.Tensor, audio_features: Dict) -> Tuple[torch.Tensor, Dict]:
        """Add Gaussian noise to inputs"""
        noise_std = 0.01
        img_noise = torch.randn_like(imgs) * noise_std
        
        noisy_imgs = imgs + img_noise
        noisy_audio = {}
        for k, v in audio_features.items():
            audio_noise = torch.randn_like(v) * noise_std
            noisy_audio[k] = v + audio_noise
        
        return noisy_imgs, noisy_audio
    
    def _apply_dropout_perturbation(self, imgs: torch.Tensor, audio_features: Dict) -> Tuple[torch.Tensor, Dict]:
        """Apply dropout as perturbation"""
        dropout = nn.Dropout(p=0.1)
        
        perturbed_imgs = dropout(imgs)
        perturbed_audio = {}
        for k, v in audio_features.items():
            perturbed_audio[k] = dropout(v)
        
        return perturbed_imgs, perturbed_audio
    
    def _apply_time_shift(self, imgs: torch.Tensor, audio_features: Dict) -> Tuple[torch.Tensor, Dict]:
        """Apply time shift to audio features"""
        shift_amount = 5
        perturbed_audio = {}
        
        for k, v in audio_features.items():
            if v.dim() == 3:  # [B, H, W]
                if shift_amount > 0:
                    shifted = torch.cat([v[:, :, shift_amount:], v[:, :, :shift_amount]], dim=2)
                else:
                    shifted = torch.cat([v[:, :, shift_amount:], v[:, :, :shift_amount]], dim=2)
                perturbed_audio[k] = shifted
            else:
                perturbed_audio[k] = v
        
        return imgs, perturbed_audio
    
    def save_model_results(self, model_name: str, save_path: Path):
        """Save individual model evaluation results"""
        model_dir = save_path / model_name
        model_dir.mkdir(exist_ok=True)
        
        # Save metrics as JSON
        with open(model_dir / 'metrics.json', 'w') as f:
            json.dump(self.evaluation_results[model_name], f, indent=2)
    
    def generate_evaluation_report(self, save_path: Path):
        """Generate comprehensive evaluation report"""
        report_path = save_path / 'comprehensive_report.md'
        
        with open(report_path, 'w') as f:
            f.write("# Comprehensive Model Evaluation Report\n\n")
            
            # Model overview
            f.write("## Model Overview\n\n")
            for model_name in self.evaluation_results.keys():
                if model_name != 'comparative':
                    f.write(f"- **{model_name}**\n")
            
            # Basic metrics comparison
            f.write("\n## Performance Metrics Comparison\n\n")
            f.write("| Model | Accuracy | Precision | Recall | F1-Score | AUC |\n")
            f.write("|-------|----------|-----------|--------|-----------|-----|\n")
            
            for model_name in self.evaluation_results.keys():
                if model_name != 'comparative':
                    metrics = self.evaluation_results[model_name]['basic_metrics']
                    f.write(f"| {model_name} | {metrics['accuracy']:.3f} | "
                           f"{metrics['precision']:.3f} | {metrics['recall']:.3f} | "
                           f"{metrics['f1_score']:.3f} | {metrics['auc']:.3f} |\n")
            
            # Best model analysis
            if 'comparative' in self.evaluation_results:
                f.write("\n## Best Model Analysis\n\n")
                rankings = self.evaluation_results['comparative']['model_rankings']
                
                for metric, ranking in rankings.items():
                    best_model = ranking[0][0]
                    best_score = ranking[0][1]
                    f.write(f"- **{metric.replace('_', ' ').title()}**: {best_model} ({best_score:.3f})\n")
            
            # Detailed analysis
            f.write("\n## Detailed Analysis\n\n")
            for model_name in self.evaluation_results.keys():
                if model_name != 'comparative':
                    f.write(f"### {model_name}\n\n")
                    
                    # Calibration
                    calib = self.evaluation_results[model_name]['detailed_metrics']['calibration']
                    f.write(f"- **Expected Calibration Error**: {calib['expected_calibration_error']:.4f}\n")
                    f.write(f"- **Brier Score**: {calib['brier_score']:.4f}\n")
                    
                    # Confidence
                    conf = self.evaluation_results[model_name]['detailed_metrics']['confidence']
                    f.write(f"- **Mean Confidence**: {conf['mean_confidence']:.3f}\n")
                    f.write(f"- **Confidence-Accuracy Correlation**: {conf['confidence_accuracy_correlation']:.3f}\n")
                    
                    f.write("\n")
        
        logger.info(f"Evaluation report saved to {report_path}")
    
    def create_evaluation_visualizations(self, save_path: Path):
        """Create comprehensive evaluation visualizations"""
        viz_path = save_path / 'visualizations'
        viz_path.mkdir(exist_ok=True)
        
        # 1. Performance comparison
        self._plot_performance_comparison(viz_path)
        
        # 2. Confusion matrices
        self._plot_confusion_matrices(viz_path)
        
        # 3. Calibration curves
        self._plot_calibration_curves(viz_path)
        
        # 4. Error analysis
        self._plot_error_analysis(viz_path)
        
        # 5. Confidence distributions
        self._plot_confidence_distributions(viz_path)
        
        logger.info(f"Visualizations saved to {viz_path}")
    
    def _plot_performance_comparison(self, save_path: Path):
        """Plot performance comparison across models"""
        if len(self.evaluation_results) < 2:
            return
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        model_names = [name for name in self.evaluation_results.keys() if name != 'comparative']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            if i >= len(axes):
                break
                
            values = []
            for model_name in model_names:
                value = self.evaluation_results[model_name]['basic_metrics'].get(metric, 0)
                values.append(value)
            
            bars = axes[i].bar(model_names, values, alpha=0.8)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].set_ylim(0, 1)
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        # Remove extra subplot
        if len(metrics) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.tight_layout()
        plt.savefig(save_path / 'performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confusion_matrices(self, save_path: Path):
        """Plot confusion matrices for all models"""
        model_names = [name for name in self.evaluation_results.keys() if name != 'comparative']
        
        n_models = len(model_names)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for i, model_name in enumerate(model_names):
            cm = np.array(self.evaluation_results[model_name]['basic_metrics']['confusion_matrix'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['Healthy', 'COVID'], yticklabels=['Healthy', 'COVID'])
            axes[i].set_title(f'{model_name} Confusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(save_path / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_calibration_curves(self, save_path: Path):
        """Plot calibration curves"""
        model_names = [name for name in self.evaluation_results.keys() if name != 'comparative']
        
        plt.figure(figsize=(10, 8))
        
        for model_name in model_names:
            metrics = self.evaluation_results[model_name]['basic_metrics']
            probabilities = np.array(metrics['probabilities'])
            labels = np.array(metrics['labels'])
            
            if len(np.unique(labels)) == 2:
                fraction_of_positives, mean_predicted_value = calibration_curve(labels, probabilities[:, 1], n_bins=10)
                plt.plot(mean_predicted_value, fraction_of_positives, "s-", 
                        label=f"{model_name} (ECE: {self.evaluation_results[model_name]['detailed_metrics']['calibration']['expected_calibration_error']:.3f})")
        
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.xlabel("Mean predicted value")
        plt.ylabel("Fraction of positives")
        plt.title("Calibration curves")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_path / 'calibration_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_error_analysis(self, save_path: Path):
        """Plot error analysis"""
        model_names = [name for name in self.evaluation_results.keys() if name != 'comparative']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Error rates
        error_rates = []
        for model_name in model_names:
            error_rate = self.evaluation_results[model_name]['error_analysis']['error_rate']
            error_rates.append(error_rate)
        
        bars = axes[0].bar(model_names, error_rates, alpha=0.8, color='coral')
        axes[0].set_title('Error Rates by Model')
        axes[0].set_ylabel('Error Rate')
        axes[0].tick_params(axis='x', rotation=45)
        
        for bar, rate in zip(bars, error_rates):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                       f'{rate:.3f}', ha='center', va='bottom')
        
        # Confidence analysis
        correct_conf = []
        incorrect_conf = []
        
        for model_name in model_names:
            conf_analysis = self.evaluation_results[model_name]['confidence_analysis']
            correct_conf.append(conf_analysis['correct_predictions']['mean_confidence'])
            incorrect_conf.append(conf_analysis['incorrect_predictions']['mean_confidence'])
        
        x = np.arange(len(model_names))
        width = 0.35
        
        axes[1].bar(x - width/2, correct_conf, width, label='Correct', alpha=0.8, color='green')
        axes[1].bar(x + width/2, incorrect_conf, width, label='Incorrect', alpha=0.8, color='red')
        
        axes[1].set_title('Confidence Analysis')
        axes[1].set_ylabel('Mean Confidence')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(model_names, rotation=45)
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(save_path / 'error_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confidence_distributions(self, save_path: Path):
        """Plot confidence distributions"""
        model_names = [name for name in self.evaluation_results.keys() if name != 'comparative']
        
        plt.figure(figsize=(12, 8))
        
        for model_name in model_names:
            metrics = self.evaluation_results[model_name]['basic_metrics']
            probabilities = np.array(metrics['probabilities'])
            labels = np.array(metrics['labels'])
            
            confidences = np.max(probabilities, axis=1)
            correct = (np.argmax(probabilities, axis=1) == labels)
            
            plt.hist(confidences[correct], bins=20, alpha=0.5, label=f'{model_name} Correct')
            plt.hist(confidences[~correct], bins=20, alpha=0.5, label=f'{model_name} Incorrect')
        
        plt.xlabel('Confidence')
        plt.ylabel('Frequency')
        plt.title('Confidence Distributions')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_path / 'confidence_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Example usage of the evaluation framework"""
    # This would be used with actual models and data loaders
    logger.info("Model evaluation framework initialized")
    
    # Example:
    # models = {'teacher': teacher_model, 'student': student_model}
    # evaluator = ModelEvaluator(models)
    # results = evaluator.comprehensive_evaluation(test_loader)
    # benchmark_results = evaluator.benchmark_models(test_loader)
    
    logger.info("Evaluation completed!")


if __name__ == "__main__":
    main()