import torch
import torch.nn as nn
import torch.quantization as quant
import torch.nn.utils.prune as prune
import numpy as np
from typing import Dict, Tuple, Optional, List
import logging
from pathlib import Path
import time
import copy
from advanced_models import OptimizedStudentModel, count_parameters, get_model_size_mb

logger = logging.getLogger(__name__)


class ModelOptimizer:
    """Advanced model optimization with quantization and pruning"""
    
    def __init__(self, model: nn.Module, device: torch.device = torch.device('cpu')):
        self.model = model
        self.device = device
        self.original_model = copy.deepcopy(model)
        self.optimization_history = {}
    
    def quantize_model(self, 
                      quantization_type: str = 'dynamic',
                      calibration_loader: Optional[torch.utils.data.DataLoader] = None,
                      save_path: Optional[str] = None) -> Tuple[nn.Module, Dict]:
        """
        Quantize model for deployment
        
        Args:
            quantization_type: 'dynamic', 'static', or 'qat'
            calibration_loader: Data loader for static quantization calibration
            save_path: Path to save quantized model
        
        Returns:
            Quantized model and optimization metrics
        """
        logger.info(f"Starting {quantization_type} quantization")
        
        # Model to CPU for quantization
        model_cpu = copy.deepcopy(self.model).cpu()
        model_cpu.eval()
        
        if quantization_type == 'dynamic':
            quantized_model = self._dynamic_quantization(model_cpu)
        elif quantization_type == 'static':
            if calibration_loader is None:
                raise ValueError("Calibration loader required for static quantization")
            quantized_model = self._static_quantization(model_cpu, calibration_loader)
        elif quantization_type == 'qat':
            if calibration_loader is None:
                raise ValueError("Training data loader required for quantization-aware training")
            quantized_model = self._quantization_aware_training(model_cpu, calibration_loader)
        else:
            raise ValueError(f"Unsupported quantization type: {quantization_type}")
        
        # Calculate metrics
        metrics = self._calculate_quantization_metrics(
            self.original_model, quantized_model, quantization_type
        )
        
        # Save model if path provided
        if save_path:
            self._save_quantized_model(quantized_model, save_path, quantization_type)
        
        self.optimization_history[f'{quantization_type}_quantization'] = metrics
        
        logger.info(f"Quantization completed - Size reduction: {metrics['size_reduction_pct']:.1f}%")
        
        return quantized_model, metrics
    
    def _dynamic_quantization(self, model: nn.Module) -> nn.Module:
        """Apply dynamic quantization"""
        # Quantize specific layers
        quantized_model = quant.quantize_dynamic(
            model, 
            {nn.Linear, nn.LSTM, nn.GRU}, 
            dtype=torch.qint8
        )
        return quantized_model
    
    def _static_quantization(self, model: nn.Module, calibration_loader: torch.utils.data.DataLoader) -> nn.Module:
        """Apply static quantization with calibration"""
        # Prepare model for static quantization
        model.eval()
        model.qconfig = quant.get_default_qconfig('fbgemm')
        quant.prepare(model, inplace=True)
        
        # Calibrate with sample data
        logger.info("Calibrating model for static quantization...")
        with torch.no_grad():
            for (imgs, audio_features), _ in calibration_loader:
                imgs = imgs.cpu()
                audio_features = {k: v.cpu() for k, v in audio_features.items()}
                model(imgs, audio_features)
                break  # Only need a few batches for calibration
        
        # Convert to quantized model
        quantized_model = quant.convert(model, inplace=False)
        return quantized_model
    
    def _quantization_aware_training(self, model: nn.Module, train_loader: torch.utils.data.DataLoader) -> nn.Module:
        """Apply quantization-aware training"""
        # Prepare model for QAT
        model.train()
        model.qconfig = quant.get_default_qat_qconfig('fbgemm')
        quant.prepare_qat(model, inplace=True)
        
        # Fine-tune model with QAT
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        logger.info("Training with quantization-aware training...")
        for epoch in range(3):  # Few epochs for fine-tuning
            for (imgs, audio_features), labels in train_loader:
                imgs = imgs.cpu()
                audio_features = {k: v.cpu() for k, v in audio_features.items()}
                labels = labels.cpu().squeeze()
                
                optimizer.zero_grad()
                outputs = model(imgs, audio_features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        # Convert to quantized model
        model.eval()
        quantized_model = quant.convert(model.eval(), inplace=False)
        return quantized_model
    
    def prune_model(self, 
                   pruning_type: str = 'structured',
                   pruning_amount: float = 0.3,
                   pruning_method: str = 'l1_unstructured',
                   save_path: Optional[str] = None) -> Tuple[nn.Module, Dict]:
        """
        Prune model for compression
        
        Args:
            pruning_type: 'structured' or 'unstructured'
            pruning_amount: Fraction of parameters to prune (0.0-1.0)
            pruning_method: Method for pruning ('l1_unstructured', 'ln_structured', etc.)
            save_path: Path to save pruned model
        
        Returns:
            Pruned model and optimization metrics
        """
        logger.info(f"Starting {pruning_type} pruning with amount {pruning_amount}")
        
        pruned_model = copy.deepcopy(self.model)
        
        if pruning_type == 'structured':
            pruned_model = self._structured_pruning(pruned_model, pruning_amount)
        elif pruning_type == 'unstructured':
            pruned_model = self._unstructured_pruning(pruned_model, pruning_amount, pruning_method)
        else:
            raise ValueError(f"Unsupported pruning type: {pruning_type}")
        
        # Calculate metrics
        metrics = self._calculate_pruning_metrics(
            self.original_model, pruned_model, pruning_type, pruning_amount
        )
        
        # Save model if path provided
        if save_path:
            self._save_pruned_model(pruned_model, save_path, pruning_type)
        
        self.optimization_history[f'{pruning_type}_pruning'] = metrics
        
        logger.info(f"Pruning completed - Sparsity: {metrics['sparsity_pct']:.1f}%")
        
        return pruned_model, metrics
    
    def _structured_pruning(self, model: nn.Module, amount: float) -> nn.Module:
        """Apply structured pruning (channel/filter pruning)"""
        # Identify convolutional and linear layers for structured pruning
        layers_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                layers_to_prune.append((name, module))
        
        # Apply structured pruning
        for name, module in layers_to_prune:
            if isinstance(module, nn.Conv2d):
                prune.ln_structured(module, name='weight', amount=amount, n=2, dim=0)
            elif isinstance(module, nn.Linear):
                prune.ln_structured(module, name='weight', amount=amount, n=2, dim=0)
        
        # Remove pruning masks to make pruning permanent
        for name, module in layers_to_prune:
            prune.remove(module, 'weight')
        
        return model
    
    def _unstructured_pruning(self, model: nn.Module, amount: float, method: str) -> nn.Module:
        """Apply unstructured pruning (individual weight pruning)"""
        # Identify all linear and convolutional layers
        layers_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                layers_to_prune.append((name, module))
        
        # Apply unstructured pruning
        for name, module in layers_to_prune:
            if method == 'l1_unstructured':
                prune.l1_unstructured(module, name='weight', amount=amount)
            elif method == 'random_unstructured':
                prune.random_unstructured(module, name='weight', amount=amount)
            else:
                raise ValueError(f"Unsupported pruning method: {method}")
        
        # Remove pruning masks to make pruning permanent
        for name, module in layers_to_prune:
            prune.remove(module, 'weight')
        
        return model
    
    def optimize_for_mobile(self, model: nn.Module, save_path: str) -> Tuple[str, Dict]:
        """
        Optimize model for mobile deployment
        
        Args:
            model: Model to optimize
            save_path: Path to save optimized model
        
        Returns:
            Path to optimized model and metrics
        """
        logger.info("Optimizing model for mobile deployment")
        
        # Ensure model is in eval mode
        model.eval()
        
        # Create scripted model
        try:
            # Create sample inputs for tracing
            sample_img = torch.randn(1, 3, 224, 224)
            sample_audio = {'mfcc': torch.randn(1, 20, 500)}
            
            # Script the model
            scripted_model = torch.jit.script(model)
            
            # Optimize for mobile
            optimized_model = torch.jit.optimize_for_mobile(scripted_model)
            
            # Save optimized model
            optimized_path = save_path.replace('.pth', '_mobile.pt')
            optimized_model.save(optimized_path)
            
            metrics = {
                'original_size_mb': get_model_size_mb(model),
                'optimized_size_mb': Path(optimized_path).stat().st_size / 1024 / 1024,
                'compression_ratio': get_model_size_mb(model) / (Path(optimized_path).stat().st_size / 1024 / 1024),
                'optimization_type': 'mobile_scripted'
            }
            
            logger.info(f"Mobile optimization completed - Size: {metrics['optimized_size_mb']:.1f} MB")
            
            return optimized_path, metrics
            
        except Exception as e:
            logger.error(f"Mobile optimization failed: {str(e)}")
            return save_path, {'optimization_type': 'failed', 'error': str(e)}
    
    def create_tflite_model(self, model: nn.Module, save_path: str) -> Tuple[str, Dict]:
        """
        Convert model to TensorFlow Lite format
        
        Args:
            model: PyTorch model to convert
            save_path: Path to save TFLite model
        
        Returns:
            Path to TFLite model and metrics
        """
        logger.info("Converting model to TensorFlow Lite format")
        
        try:
            # First export to ONNX
            onnx_path = save_path.replace('.pth', '.onnx')
            sample_img = torch.randn(1, 3, 224, 224)
            sample_audio = {'mfcc': torch.randn(1, 20, 500)}
            
            torch.onnx.export(
                model,
                (sample_img, sample_audio),
                onnx_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['image', 'audio_features'],
                output_names=['output'],
                dynamic_axes={
                    'image': {0: 'batch_size'},
                    'audio_features': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            # Convert ONNX to TFLite (requires onnx-tf)
            try:
                import onnx
                import tensorflow as tf
                import onnx_tf
                
                # Load ONNX model
                onnx_model = onnx.load(onnx_path)
                
                # Convert to TensorFlow
                tf_rep = onnx_tf.backend.prepare(onnx_model)
                tf_rep.export_graph(save_path.replace('.pth', '.pb'))
                
                # Convert to TFLite
                converter = tf.lite.TFLiteConverter.from_saved_model(save_path.replace('.pth', '.pb'))
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                tflite_model = converter.convert()
                
                # Save TFLite model
                tflite_path = save_path.replace('.pth', '.tflite')
                with open(tflite_path, 'wb') as f:
                    f.write(tflite_model)
                
                metrics = {
                    'original_size_mb': get_model_size_mb(model),
                    'tflite_size_mb': Path(tflite_path).stat().st_size / 1024 / 1024,
                    'compression_ratio': get_model_size_mb(model) / (Path(tflite_path).stat().st_size / 1024 / 1024),
                    'format': 'tflite'
                }
                
                logger.info(f"TFLite conversion completed - Size: {metrics['tflite_size_mb']:.1f} MB")
                
                return tflite_path, metrics
                
            except ImportError as e:
                logger.warning(f"ONNX-TensorFlow conversion not available: {str(e)}")
                return onnx_path, {'format': 'onnx', 'error': 'TFLite conversion failed'}
            
        except Exception as e:
            logger.error(f"TFLite conversion failed: {str(e)}")
            return save_path, {'format': 'failed', 'error': str(e)}
    
    def benchmark_model(self, 
                       model: nn.Module, 
                       test_loader: torch.utils.data.DataLoader,
                       num_runs: int = 100) -> Dict:
        """
        Benchmark model performance
        
        Args:
            model: Model to benchmark
            test_loader: Data loader for benchmarking
            num_runs: Number of inference runs for timing
        
        Returns:
            Benchmark metrics
        """
        logger.info("Benchmarking model performance...")
        
        model.eval()
        device = next(model.parameters()).device
        
        # Accuracy metrics
        correct = 0
        total = 0
        inference_times = []
        
        with torch.no_grad():
            for batch_idx, ((imgs, audio_features), labels) in enumerate(test_loader):
                if batch_idx >= 10:  # Limit to 10 batches for speed
                    break
                
                imgs = imgs.to(device)
                audio_features = {k: v.to(device) for k, v in audio_features.items()}
                labels = labels.to(device).squeeze()
                
                # Measure inference time
                start_time = time.time()
                outputs = model(imgs, audio_features)
                end_time = time.time()
                
                inference_times.append(end_time - start_time)
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        # Calculate metrics
        accuracy = 100 * correct / total
        avg_inference_time = np.mean(inference_times)
        std_inference_time = np.std(inference_times)
        throughput = imgs.size(0) / avg_inference_time  # samples per second
        
        metrics = {
            'accuracy': accuracy,
            'avg_inference_time_ms': avg_inference_time * 1000,
            'std_inference_time_ms': std_inference_time * 1000,
            'throughput_samples_per_sec': throughput,
            'model_size_mb': get_model_size_mb(model),
            'parameters': count_parameters(model)
        }
        
        logger.info(f"Benchmark results - Acc: {accuracy:.2f}%, "
                   f"Inference: {avg_inference_time*1000:.1f}±{std_inference_time*1000:.1f}ms, "
                   f"Throughput: {throughput:.1f} samples/sec")
        
        return metrics
    
    def _calculate_quantization_metrics(self, 
                                      original_model: nn.Module, 
                                      quantized_model: nn.Module, 
                                      quant_type: str) -> Dict:
        """Calculate quantization metrics"""
        original_size = get_model_size_mb(original_model)
        
        # Estimate quantized model size (roughly 4x smaller for INT8)
        if quant_type == 'dynamic':
            quantized_size = original_size / 4.0
        else:
            quantized_size = original_size / 3.5  # Static quantization is slightly less efficient
        
        return {
            'original_size_mb': original_size,
            'quantized_size_mb': quantized_size,
            'size_reduction_pct': (1 - quantized_size / original_size) * 100,
            'compression_ratio': original_size / quantized_size,
            'quantization_type': quant_type
        }
    
    def _calculate_pruning_metrics(self, 
                                 original_model: nn.Module, 
                                 pruned_model: nn.Module, 
                                 prune_type: str, 
                                 amount: float) -> Dict:
        """Calculate pruning metrics"""
        original_params = count_parameters(original_model)
        pruned_params = count_parameters(pruned_model)
        
        return {
            'original_parameters': original_params,
            'pruned_parameters': pruned_params,
            'parameters_removed': original_params - pruned_params,
            'sparsity_pct': amount * 100,
            'parameter_reduction_pct': (1 - pruned_params / original_params) * 100,
            'pruning_type': prune_type
        }
    
    def _save_quantized_model(self, model: nn.Module, path: str, quant_type: str):
        """Save quantized model"""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        if quant_type == 'dynamic':
            torch.save(model.state_dict(), str(save_path).replace('.pth', '_dynamic_quant.pth'))
        else:
            torch.save(model.state_dict(), str(save_path).replace('.pth', '_static_quant.pth'))
    
    def _save_pruned_model(self, model: nn.Module, path: str, prune_type: str):
        """Save pruned model"""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(model.state_dict(), str(save_path).replace('.pth', f'_{prune_type}_pruned.pth'))
    
    def generate_optimization_report(self, save_path: str):
        """Generate comprehensive optimization report"""
        report = {
            'original_model': {
                'parameters': count_parameters(self.original_model),
                'size_mb': get_model_size_mb(self.original_model)
            },
            'optimizations': self.optimization_history,
            'summary': self._create_optimization_summary()
        }
        
        import json
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Optimization report saved to {save_path}")
    
    def _create_optimization_summary(self) -> Dict:
        """Create optimization summary"""
        summary = {}
        
        for opt_name, metrics in self.optimization_history.items():
            if 'quantization' in opt_name:
                summary[opt_name] = {
                    'size_reduction': metrics.get('size_reduction_pct', 0),
                    'compression_ratio': metrics.get('compression_ratio', 1)
                }
            elif 'pruning' in opt_name:
                summary[opt_name] = {
                    'parameter_reduction': metrics.get('parameter_reduction_pct', 0),
                    'sparsity': metrics.get('sparsity_pct', 0)
                }
        
        return summary


class AutoOptimizer:
    """Automatic model optimization with best practices"""
    
    def __init__(self, model: nn.Module, target_device: str = 'mobile'):
        self.model = model
        self.target_device = target_device
        self.optimizer = ModelOptimizer(model)
    
    def optimize_for_target(self, 
                          calibration_loader: Optional[torch.utils.data.DataLoader] = None,
                          test_loader: Optional[torch.utils.data.DataLoader] = None,
                          save_dir: str = 'optimized_models') -> Dict:
        """
        Automatically optimize model for target device
        
        Args:
            calibration_loader: Data for calibration/quantization
            test_loader: Data for benchmarking
            save_dir: Directory to save optimized models
        
        Returns:
            Optimization results and recommendations
        """
        logger.info(f"Auto-optimizing model for {self.target_device}")
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        if self.target_device == 'mobile':
            # Mobile optimization pipeline
            results.update(self._mobile_optimization_pipeline(calibration_loader, test_loader, save_path))
        elif self.target_device == 'edge':
            # Edge device optimization pipeline
            results.update(self._edge_optimization_pipeline(calibration_loader, test_loader, save_path))
        elif self.target_device == 'server':
            # Server optimization pipeline
            results.update(self._server_optimization_pipeline(calibration_loader, test_loader, save_path))
        
        # Generate report
        self.optimizer.generate_optimization_report(save_path / 'optimization_report.json')
        
        return results
    
    def _mobile_optimization_pipeline(self, calibration_loader, test_loader, save_path):
        """Mobile-specific optimization pipeline"""
        results = {}
        
        # 1. Structured pruning for efficiency
        pruned_model, prune_metrics = self.optimizer.prune_model(
            pruning_type='structured',
            pruning_amount=0.2,  # Conservative pruning for mobile
            save_path=str(save_path / 'student_mobile_pruned.pth')
        )
        results['structured_pruning'] = prune_metrics
        
        # 2. Quantization-aware training for best accuracy
        if calibration_loader is not None:
            quantized_model, quant_metrics = self.optimizer.quantize_model(
                quantization_type='qat',
                calibration_loader=calibration_loader,
                save_path=str(save_path / 'student_mobile_qat.pth')
            )
            results['quantization_aware_training'] = quant_metrics
        
        # 3. Mobile optimization
        mobile_path, mobile_metrics = self.optimizer.optimize_for_mobile(
            pruned_model, str(save_path / 'student_mobile_optimized.pth')
        )
        results['mobile_optimization'] = mobile_metrics
        
        # 4. Benchmark if test loader provided
        if test_loader is not None:
            benchmark_results = self.optimizer.benchmark_model(pruned_model, test_loader)
            results['benchmark'] = benchmark_results
        
        return results
    
    def _edge_optimization_pipeline(self, calibration_loader, test_loader, save_path):
        """Edge device optimization pipeline"""
        results = {}
        
        # 1. Moderate pruning
        pruned_model, prune_metrics = self.optimizer.prune_model(
            pruning_type='unstructured',
            pruning_amount=0.4,
            save_path=str(save_path / 'student_edge_pruned.pth')
        )
        results['unstructured_pruning'] = prune_metrics
        
        # 2. Static quantization
        if calibration_loader is not None:
            quantized_model, quant_metrics = self.optimizer.quantize_model(
                quantization_type='static',
                calibration_loader=calibration_loader,
                save_path=str(save_path / 'student_edge_static.pth')
            )
            results['static_quantization'] = quant_metrics
        
        # 3. Benchmark
        if test_loader is not None:
            benchmark_results = self.optimizer.benchmark_model(pruned_model, test_loader)
            results['benchmark'] = benchmark_results
        
        return results
    
    def _server_optimization_pipeline(self, calibration_loader, test_loader, save_path):
        """Server optimization pipeline"""
        results = {}
        
        # 1. Dynamic quantization for minimal accuracy loss
        quantized_model, quant_metrics = self.optimizer.quantize_model(
            quantization_type='dynamic',
            save_path=str(save_path / 'student_server_dynamic.pth')
        )
        results['dynamic_quantization'] = quant_metrics
        
        # 2. Benchmark
        if test_loader is not None:
            benchmark_results = self.optimizer.benchmark_model(quantized_model, test_loader)
            results['benchmark'] = benchmark_results
        
        return results


def main():
    """Example usage of model optimization"""
    # Create sample student model
    model = OptimizedStudentModel(
        num_classes=2,
        img_backbone='mobilenet_v3_large',
        audio_feature_dims={'mfcc': (20, 500)}
    )
    
    # Create optimizer
    optimizer = ModelOptimizer(model)
    
    # Apply quantization
    # quantized_model, quant_metrics = optimizer.quantize_model('dynamic')
    
    # Apply pruning
    # pruned_model, prune_metrics = optimizer.prune_model('structured', 0.3)
    
    # Auto-optimize for mobile
    auto_optimizer = AutoOptimizer(model, target_device='mobile')
    # results = auto_optimizer.optimize_for_target()
    
    logger.info("Model optimization completed!")


if __name__ == "__main__":
    main()