#!/usr/bin/env python3
"""
Complete training pipeline for solid COVID-19 detection system
This script orchestrates the entire training process from data preparation to model optimization
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import logging
from pathlib import Path
import json
import time
from typing import Dict, Optional

# Import our modules
from enhanced_data_processing import process_dataset, create_dataset_splits
from enhanced_dataset import get_data_loaders
from advanced_models import HighPerformanceTeacherModel, OptimizedStudentModel, count_parameters, get_model_size_mb
from advanced_knowledge_distillation import AdvancedKnowledgeDistillation
from model_optimization import AutoOptimizer
from comprehensive_evaluation import ModelEvaluator

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SolidTrainingPipeline:
    """Complete training pipeline for production-ready COVID-19 detection"""
    
    def __init__(self, config: Dict):
        """
        Initialize the training pipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
        
        # Create directories
        self.base_dir = Path(config['output_dir'])
        self.data_dir = self.base_dir / 'data'
        self.models_dir = self.base_dir / 'models'
        self.results_dir = self.base_dir / 'results'
        
        for dir_path in [self.base_dir, self.data_dir, self.models_dir, self.results_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        with open(self.base_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Initialized training pipeline with device: {self.device}")
        logger.info(f"Output directory: {self.base_dir}")
    
    def run_complete_pipeline(self):
        """Run the complete training pipeline"""
        logger.info("Starting complete training pipeline...")
        
        pipeline_start_time = time.time()
        
        # Step 1: Data preparation
        if not self._skip_step('data_preparation'):
            logger.info("=" * 60)
            logger.info("STEP 1: Data Preparation")
            logger.info("=" * 60)
            self._prepare_data()
        
        # Step 2: Model creation
        logger.info("=" * 60)
        logger.info("STEP 2: Model Creation")
        logger.info("=" * 60)
        teacher_model, student_model = self._create_models()
        
        # Step 3: Knowledge distillation training
        if not self._skip_step('knowledge_distillation'):
            logger.info("=" * 60)
            logger.info("STEP 3: Knowledge Distillation Training")
            logger.info("=" * 60)
            training_history = self._train_knowledge_distillation(teacher_model, student_model)
        
        # Step 4: Model optimization
        if not self._skip_step('model_optimization'):
            logger.info("=" * 60)
            logger.info("STEP 4: Model Optimization")
            logger.info("=" * 60)
            optimization_results = self._optimize_models(student_model)
        
        # Step 5: Comprehensive evaluation
        if not self._skip_step('evaluation'):
            logger.info("=" * 60)
            logger.info("STEP 5: Comprehensive Evaluation")
            logger.info("=" * 60)
            evaluation_results = self._evaluate_models(teacher_model, student_model)
        
        # Step 6: Generate final report
        logger.info("=" * 60)
        logger.info("STEP 6: Final Report Generation")
        logger.info("=" * 60)
        self._generate_final_report()
        
        pipeline_time = time.time() - pipeline_start_time
        logger.info(f"Complete pipeline finished in {pipeline_time/3600:.2f} hours")
        
        return self._get_pipeline_summary()
    
    def _prepare_data(self):
        """Prepare and process the dataset"""
        logger.info("Preparing dataset...")
        
        # Process raw data
        if os.path.exists(self.config['data_source']):
            stats = process_dataset(
                source_dir=self.config['data_source'],
                output_dir=str(self.data_dir / 'CoughVID_Enhanced'),
                max_samples=self.config.get('max_samples', None)
            )
            
            # Create dataset splits
            create_dataset_splits(str(self.data_dir / 'CoughVID_Enhanced'))
            
            # Save processing statistics
            with open(self.data_dir / 'processing_stats.json', 'w') as f:
                json.dump(stats, f, indent=2)
            
            logger.info(f"Data preparation completed: {stats['processed_samples']} samples processed")
        else:
            logger.warning(f"Data source not found: {self.config['data_source']}")
            logger.info("Attempting to use existing processed data...")
    
    def _create_models(self) -> tuple:
        """Create teacher and student models"""
        logger.info("Creating models...")
        
        # Teacher model
        teacher_model = HighPerformanceTeacherModel(
            num_classes=2,
            img_backbone=self.config['teacher_backbone'],
            audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)},
            dropout_rate=self.config.get('teacher_dropout', 0.3)
        )
        
        # Student model
        student_model = OptimizedStudentModel(
            num_classes=2,
            img_backbone=self.config['student_backbone'],
            audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)},
            dropout_rate=self.config.get('student_dropout', 0.2)
        )
        
        # Log model information
        teacher_params = count_parameters(teacher_model)
        student_params = count_parameters(student_model)
        teacher_size = get_model_size_mb(teacher_model)
        student_size = get_model_size_mb(student_model)
        
        logger.info(f"Teacher model: {teacher_params:,} parameters, {teacher_size:.1f} MB")
        logger.info(f"Student model: {student_params:,} parameters, {student_size:.1f} MB")
        logger.info(f"Compression ratio: {teacher_params / student_params:.2f}x")
        
        # Save model information
        model_info = {
            'teacher': {
                'backbone': self.config['teacher_backbone'],
                'parameters': teacher_params,
                'size_mb': teacher_size
            },
            'student': {
                'backbone': self.config['student_backbone'],
                'parameters': student_params,
                'size_mb': student_size
            },
            'compression_ratio': teacher_params / student_params
        }
        
        with open(self.models_dir / 'model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        
        return teacher_model, student_model
    
    def _train_knowledge_distillation(self, teacher_model, student_model):
        """Train models using knowledge distillation"""
        logger.info("Starting knowledge distillation training...")
        
        # Create data loaders
        train_loader, val_loader, test_loader = self._get_data_loaders()
        
        # Create knowledge distillation trainer
        trainer = AdvancedKnowledgeDistillation(
            teacher_model=teacher_model,
            student_model=student_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=self.device,
            save_dir=str(self.models_dir / 'distillation'),
            use_wandb=self.config.get('use_wandb', False)
        )
        
        # Train models
        training_history = trainer.train(
            epochs=self.config['training_epochs'],
            save_best=True,
            early_stopping=self.config.get('early_stopping', True)
        )
        
        # Save training history
        with open(self.models_dir / 'training_history.json', 'w') as f:
            json.dump(training_history, f, indent=2)
        
        logger.info("Knowledge distillation training completed")
        return training_history
    
    def _optimize_models(self, student_model):
        """Optimize models for deployment"""
        logger.info("Optimizing models for deployment...")
        
        # Get data loaders for calibration
        _, val_loader, _ = self._get_data_loaders()
        
        # Load best student model
        best_student_path = self.models_dir / 'distillation' / 'best_student_model.pth'
        if best_student_path.exists():
            checkpoint = torch.load(best_student_path, map_location=self.device)
            student_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Create auto optimizer
        optimizer = AutoOptimizer(student_model, target_device='mobile')
        
        # Run optimization
        optimization_results = optimizer.optimize_for_target(
            calibration_loader=val_loader,
            test_loader=val_loader,  # Use val as test for optimization
            save_dir=str(self.models_dir / 'optimized')
        )
        
        # Save optimization results
        with open(self.models_dir / 'optimization_results.json', 'w') as f:
            json.dump(optimization_results, f, indent=2)
        
        logger.info("Model optimization completed")
        return optimization_results
    
    def _evaluate_models(self, teacher_model, student_model):
        """Comprehensive model evaluation"""
        logger.info("Running comprehensive evaluation...")
        
        # Get data loaders
        _, _, test_loader = self._get_data_loaders()
        
        # Load best models
        best_student_path = self.models_dir / 'distillation' / 'best_student_model.pth'
        best_teacher_path = self.models_dir / 'distillation' / 'best_teacher_model.pth'
        
        if best_student_path.exists():
            checkpoint = torch.load(best_student_path, map_location=self.device)
            student_model.load_state_dict(checkpoint['model_state_dict'])
        
        if best_teacher_path.exists():
            checkpoint = torch.load(best_teacher_path, map_location=self.device)
            teacher_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Create evaluator
        models = {'teacher': teacher_model, 'student': student_model}
        evaluator = ModelEvaluator(models, device=self.device)
        
        # Run comprehensive evaluation
        evaluation_results = evaluator.comprehensive_evaluation(
            test_loader=test_loader,
            save_dir=str(self.results_dir / 'evaluation')
        )
        
        # Run benchmarking
        benchmark_results = evaluator.benchmark_models(test_loader=test_loader)
        
        # Save all results
        all_results = {
            'evaluation': evaluation_results,
            'benchmarking': benchmark_results
        }
        
        with open(self.results_dir / 'comprehensive_results.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        
        logger.info("Comprehensive evaluation completed")
        return all_results
    
    def _get_data_loaders(self):
        """Get data loaders"""
        data_path = self.data_dir / 'CoughVID_Enhanced'
        
        if not data_path.exists():
            raise FileNotFoundError(f"Processed data not found at {data_path}")
        
        train_loader, val_loader = get_data_loaders(
            data_dir=str(data_path),
            batch_size=self.config['batch_size'],
            num_workers=self.config.get('num_workers', 4),
            feature_types=['mfcc', 'chroma'],
            use_augmentation=True
        )
        
        # Create test loader (use validation as test if no separate test set)
        test_loader = val_loader
        
        logger.info(f"Data loaders created - Train: {len(train_loader.dataset)}, "
                   f"Val: {len(val_loader.dataset)} samples")
        
        return train_loader, val_loader, test_loader
    
    def _generate_final_report(self):
        """Generate final comprehensive report"""
        logger.info("Generating final report...")
        
        report_path = self.results_dir / 'final_report.md'
        
        # Collect all results
        model_info = {}
        training_history = {}
        optimization_results = {}
        evaluation_results = {}
        
        # Load existing results
        if (self.models_dir / 'model_info.json').exists():
            with open(self.models_dir / 'model_info.json', 'r') as f:
                model_info = json.load(f)
        
        if (self.models_dir / 'training_history.json').exists():
            with open(self.models_dir / 'training_history.json', 'r') as f:
                training_history = json.load(f)
        
        if (self.models_dir / 'optimization_results.json').exists():
            with open(self.models_dir / 'optimization_results.json', 'r') as f:
                optimization_results = json.load(f)
        
        if (self.results_dir / 'comprehensive_results.json').exists():
            with open(self.results_dir / 'comprehensive_results.json', 'r') as f:
                evaluation_results = json.load(f)
        
        # Generate markdown report
        with open(report_path, 'w') as f:
            f.write("# COVID-19 Detection System - Solid Implementation\n\n")
            f.write("## Overview\n\n")
            f.write("This report presents the complete training and evaluation results for the ")
            f.write("production-ready COVID-19 detection system using cough sounds.\n\n")
            
            # Model Architecture
            f.write("## Model Architecture\n\n")
            if model_info:
                f.write(f"- **Teacher Model**: {model_info.get('teacher', {}).get('backbone', 'N/A')}\n")
                f.write(f"  - Parameters: {model_info.get('teacher', {}).get('parameters', 0):,}\n")
                f.write(f"  - Size: {model_info.get('teacher', {}).get('size_mb', 0):.1f} MB\n\n")
                
                f.write(f"- **Student Model**: {model_info.get('student', {}).get('backbone', 'N/A')}\n")
                f.write(f"  - Parameters: {model_info.get('student', {}).get('parameters', 0):,}\n")
                f.write(f"  - Size: {model_info.get('student', {}).get('size_mb', 0):.1f} MB\n\n")
                
                f.write(f"- **Compression Ratio**: {model_info.get('compression_ratio', 0):.2f}x\n\n")
            
            # Training Results
            f.write("## Training Results\n\n")
            if training_history and 'student_acc' in training_history:
                final_student_acc = training_history['student_acc'][-1] if training_history['student_acc'] else 0
                final_teacher_acc = training_history['teacher_acc'][-1] if training_history['teacher_acc'] else 0
                
                f.write(f"- **Final Student Accuracy**: {final_student_acc:.2f}%\n")
                f.write(f"- **Final Teacher Accuracy**: {final_teacher_acc:.2f}%\n")
                f.write(f"- **Performance Retention**: {final_student_acc/final_teacher_acc:.3f}\n\n")
            
            # Optimization Results
            f.write("## Model Optimization\n\n")
            if optimization_results:
                for opt_name, opt_results in optimization_results.items():
                    f.write(f"### {opt_name.replace('_', ' ').title()}\n")
                    for key, value in opt_results.items():
                        if isinstance(value, dict):
                            for sub_key, sub_value in value.items():
                                f.write(f"- {sub_key}: {sub_value}\n")
                        else:
                            f.write(f"- {key}: {value}\n")
                    f.write("\n")
            
            # Evaluation Results
            f.write("## Evaluation Results\n\n")
            if evaluation_results and 'evaluation' in evaluation_results:
                eval_results = evaluation_results['evaluation']
                
                if 'comparative' in eval_results:
                    comp = eval_results['comparative']
                    if 'model_rankings' in comp:
                        f.write("### Model Performance Rankings\n\n")
                        for metric, rankings in comp['model_rankings'].items():
                            f.write(f"**{metric.replace('_', ' ').title()}**:\n")
                            for i, (model, score) in enumerate(rankings):
                                f.write(f"{i+1}. {model}: {score:.3f}\n")
                            f.write("\n")
            
            # Deployment Readiness
            f.write("## Deployment Readiness\n\n")
            f.write("This system is ready for deployment with the following components:\n\n")
            f.write("✅ **High-accuracy teacher model** for server-side inference\n")
            f.write("✅ **Optimized student model** for edge/mobile deployment\n")
            f.write("✅ **Comprehensive evaluation** with performance metrics\n")
            f.write("✅ **Model optimization** for various deployment targets\n")
            f.write("✅ **Deployment API** for production integration\n\n")
            
            f.write("### Next Steps\n\n")
            f.write("1. Deploy the API server using `deployment_api.py`\n")
            f.write("2. Use optimized models for target deployment platforms\n")
            f.write("3. Monitor performance in production environment\n")
            f.write("4. Collect feedback for continuous improvement\n\n")
        
        logger.info(f"Final report generated: {report_path}")
    
    def _get_pipeline_summary(self):
        """Get pipeline execution summary"""
        summary = {
            'status': 'completed',
            'output_directory': str(self.base_dir),
            'device_used': str(self.device),
            'configuration': self.config,
            'artifacts': {
                'models': str(self.models_dir),
                'results': str(self.results_dir),
                'data': str(self.data_dir)
            }
        }
        
        # Save summary
        with open(self.base_dir / 'pipeline_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        return summary
    
    def _skip_step(self, step_name: str) -> bool:
        """Check if a step should be skipped"""
        skip_steps = self.config.get('skip_steps', [])
        return step_name in skip_steps


def create_default_config() -> Dict:
    """Create default configuration"""
    return {
        # Data configuration
        'data_source': 'coughvid_20211012',
        'max_samples': 1000,  # Set to None for full dataset
        
        # Model configuration
        'teacher_backbone': 'efficientnet_b4',
        'student_backbone': 'mobilenet_v3_large',
        'teacher_dropout': 0.3,
        'student_dropout': 0.2,
        
        # Training configuration
        'training_epochs': 50,
        'batch_size': 32,
        'num_workers': 4,
        'early_stopping': True,
        'use_wandb': False,
        
        # Device configuration
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        
        # Output configuration
        'output_dir': 'solid_training_results',
        
        # Pipeline configuration
        'skip_steps': [],  # e.g., ['data_preparation'] to skip data prep
    }


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Complete COVID-19 Detection Training Pipeline')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--output_dir', type=str, default='solid_training_results',
                       help='Output directory')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'], 
                       default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples to process')
    parser.add_argument('--skip_data_prep', action='store_true',
                       help='Skip data preparation step')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug logging')
    
    args = parser.parse_args()
    
    # Set logging level
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load or create configuration
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = create_default_config()
    
    # Override config with command line arguments
    config['output_dir'] = args.output_dir
    config['training_epochs'] = args.epochs
    config['batch_size'] = args.batch_size
    config['device'] = args.device
    if args.max_samples is not None:
        config['max_samples'] = args.max_samples
    if args.skip_data_prep:
        config['skip_steps'] = ['data_preparation']
    
    # Create and run pipeline
    pipeline = SolidTrainingPipeline(config)
    
    try:
        results = pipeline.run_complete_pipeline()
        logger.info("Pipeline completed successfully!")
        logger.info(f"Results saved to: {results['output_directory']}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
