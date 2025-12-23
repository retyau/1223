from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import torch.nn as nn
import numpy as np
import librosa
import soundfile as sf
import tempfile
import os
import logging
from pathlib import Path
import json
import time
from typing import Dict, Tuple, Optional, Any
import base64
from PIL import Image
import io
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

from advanced_models import OptimizedStudentModel, HighPerformanceTeacherModel
from enhanced_data_processing import extract_audio_features

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class COVID19DetectionAPI:
    """Production-ready API for COVID-19 detection from cough sounds"""
    
    def __init__(self, 
                 model_path: str,
                 model_type: str = 'student',
                 device: str = 'cpu',
                 confidence_threshold: float = 0.5):
        """
        Initialize the API
        
        Args:
            model_path: Path to trained model
            model_type: 'student' or 'teacher'
            device: Device for inference ('cpu' or 'cuda')
            confidence_threshold: Threshold for confident predictions
        """
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for all routes
        
        self.model_type = model_type
        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold
        
        # Load model
        self.model = self._load_model(model_path, model_type)
        self.model.eval()
        
        # API metadata
        self.api_version = "1.0.0"
        self.model_info = self._get_model_info()
        
        # Statistics
        self.stats = {
            'total_requests': 0,
            'successful_predictions': 0,
            'failed_predictions': 0,
            'average_inference_time': 0.0,
            'uptime': time.time()
        }
        
        # Setup routes
        self._setup_routes()
    
    def _load_model(self, model_path: str, model_type: str) -> nn.Module:
        """Load trained model"""
        logger.info(f"Loading {model_type} model from {model_path}")
        
        try:
            if model_type == 'student':
                model = OptimizedStudentModel(
                    num_classes=2,
                    img_backbone='mobilenet_v3_large',
                    audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
                )
            elif model_type == 'teacher':
                model = HighPerformanceTeacherModel(
                    num_classes=2,
                    img_backbone='efficientnet_b4',
                    audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
                )
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            # Load state dict
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                
                logger.info(f"Model loaded successfully")
            else:
                logger.warning(f"Model file not found: {model_path}. Using untrained model.")
            
            model = model.to(self.device)
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def _get_model_info(self) -> Dict:
        """Get model information"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'model_type': self.model_type,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'device': str(self.device),
            'confidence_threshold': self.confidence_threshold
        }
    
    def _setup_routes(self):
        """Setup API routes"""
        
        @self.app.route('/', methods=['GET'])
        def root():
            """Root endpoint with API information"""
            return jsonify({
                'api_name': 'COVID-19 Cough Detection API',
                'version': self.api_version,
                'status': 'active',
                'model': self.model_info,
                'endpoints': {
                    'predict': '/predict',
                    'predict_batch': '/predict_batch',
                    'health': '/health',
                    'model_info': '/model_info',
                    'stats': '/stats'
                }
            })
        
        @self.app.route('/health', methods=['GET'])
        def health_check():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'uptime_seconds': int(time.time() - self.stats['uptime']),
                'model_loaded': self.model is not None,
                'device': str(self.device)
            })
        
        @self.app.route('/model_info', methods=['GET'])
        def model_info():
            """Get model information"""
            return jsonify(self.model_info)
        
        @self.app.route('/stats', methods=['GET'])
        def get_stats():
            """Get API statistics"""
            current_time = time.time()
            uptime = current_time - self.stats['uptime']
            
            return jsonify({
                **self.stats,
                'uptime_seconds': int(uptime),
                'requests_per_minute': self.stats['total_requests'] / (uptime / 60) if uptime > 0 else 0
            })
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """Predict COVID-19 from single audio file"""
            start_time = time.time()
            self.stats['total_requests'] += 1
            
            try:
                # Validate request
                if 'audio' not in request.files:
                    return jsonify({'error': 'No audio file provided'}), 400
                
                audio_file = request.files['audio']
                if audio_file.filename == '':
                    return jsonify({'error': 'No audio file selected'}), 400
                
                # Process audio file
                audio_data, sample_rate = self._load_audio_file(audio_file)
                
                # Extract features
                features = self._extract_features(audio_data, sample_rate)
                
                # Make prediction
                prediction, confidence, inference_time = self._predict_single(features)
                
                # Update statistics
                self.stats['successful_predictions'] += 1
                self._update_inference_time(inference_time)
                
                # Prepare response
                result = {
                    'prediction': 'COVID-19' if prediction == 1 else 'Healthy',
                    'confidence': float(confidence),
                    'inference_time_ms': inference_time * 1000,
                    'model_type': self.model_type,
                    'threshold_met': confidence >= self.confidence_threshold
                }
                
                # Add detailed probabilities if requested
                if request.args.get('include_probabilities', 'false').lower() == 'true':
                    probabilities = self._get_probabilities(features)
                    result['probabilities'] = {
                        'healthy': float(probabilities[0]),
                        'covid_19': float(probabilities[1])
                    }
                
                total_time = time.time() - start_time
                logger.info(f"Prediction completed in {total_time:.3f}s")
                
                return jsonify(result)
                
            except Exception as e:
                self.stats['failed_predictions'] += 1
                logger.error(f"Prediction failed: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/predict_batch', methods=['POST'])
        def predict_batch():
            """Predict COVID-19 from multiple audio files"""
            start_time = time.time()
            
            try:
                # Validate request
                if 'audio_files' not in request.files:
                    return jsonify({'error': 'No audio files provided'}), 400
                
                audio_files = request.files.getlist('audio_files')
                if not audio_files:
                    return jsonify({'error': 'No audio files selected'}), 400
                
                if len(audio_files) > 10:  # Limit batch size
                    return jsonify({'error': 'Maximum batch size is 10 files'}), 400
                
                results = []
                total_inference_time = 0.0
                
                for i, audio_file in enumerate(audio_files):
                    try:
                        # Process audio file
                        audio_data, sample_rate = self._load_audio_file(audio_file)
                        features = self._extract_features(audio_data, sample_rate)
                        
                        # Make prediction
                        prediction, confidence, inference_time = self._predict_single(features)
                        total_inference_time += inference_time
                        
                        results.append({
                            'file_index': i,
                            'filename': audio_file.filename,
                            'prediction': 'COVID-19' if prediction == 1 else 'Healthy',
                            'confidence': float(confidence),
                            'threshold_met': confidence >= self.confidence_threshold
                        })
                        
                    except Exception as e:
                        logger.error(f"Failed to process file {i}: {str(e)}")
                        results.append({
                            'file_index': i,
                            'filename': audio_file.filename,
                            'error': str(e)
                        })
                
                # Update statistics
                successful_count = sum(1 for r in results if 'error' not in r)
                self.stats['total_requests'] += 1
                self.stats['successful_predictions'] += successful_count
                self._update_inference_time(total_inference_time / len(results))
                
                total_time = time.time() - start_time
                logger.info(f"Batch prediction ({len(audio_files)} files) completed in {total_time:.3f}s")
                
                return jsonify({
                    'results': results,
                    'batch_stats': {
                        'total_files': len(audio_files),
                        'successful_predictions': successful_count,
                        'failed_predictions': len(audio_files) - successful_count,
                        'average_confidence': np.mean([r['confidence'] for r in results if 'confidence' in r]) if results else 0,
                        'total_time_ms': total_time * 1000
                    }
                })
                
            except Exception as e:
                self.stats['failed_predictions'] += 1
                logger.error(f"Batch prediction failed: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/predict_base64', methods=['POST'])
        def predict_base64():
            """Predict from base64 encoded audio data"""
            try:
                data = request.get_json()
                if not data or 'audio_data' not in data:
                    return jsonify({'error': 'No audio_data provided'}), 400
                
                # Decode base64 audio
                audio_bytes = base64.b64decode(data['audio_data'])
                
                # Save to temporary file
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                    tmp_file.write(audio_bytes)
                    tmp_path = tmp_file.name
                
                try:
                    # Load and process
                    audio_data, sample_rate = librosa.load(tmp_path, sr=16000)
                    features = self._extract_features(audio_data, sample_rate)
                    prediction, confidence, inference_time = self._predict_single(features)
                    
                    return jsonify({
                        'prediction': 'COVID-19' if prediction == 1 else 'Healthy',
                        'confidence': float(confidence),
                        'inference_time_ms': inference_time * 1000
                    })
                    
                finally:
                    # Clean up temporary file
                    os.unlink(tmp_path)
                    
            except Exception as e:
                logger.error(f"Base64 prediction failed: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        # Error handlers
        @self.app.errorhandler(404)
        def not_found(error):
            return jsonify({'error': 'Endpoint not found'}), 404
        
        @self.app.errorhandler(500)
        def internal_error(error):
            return jsonify({'error': 'Internal server error'}), 500
    
    def _load_audio_file(self, audio_file) -> Tuple[np.ndarray, int]:
        """Load audio file"""
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            audio_file.save(tmp_file.name)
            tmp_path = tmp_file.name
        
        try:
            # Load audio with librosa
            audio_data, sample_rate = librosa.load(tmp_path, sr=16000)
            
            # Ensure minimum length
            if len(audio_data) < 16000:  # 1 second at 16kHz
                audio_data = np.pad(audio_data, (0, 16000 - len(audio_data)), mode='constant')
            
            return audio_data, sample_rate
            
        finally:
            # Clean up temporary file
            os.unlink(tmp_path)
    
    def _extract_features(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, torch.Tensor]:
        """Extract audio features"""
        try:
            # Use the enhanced data processing function
            features = extract_audio_features(audio_data, target_sr=sample_rate)
            
            if features is None:
                raise ValueError("Feature extraction failed")
            
            # Convert to tensors and add batch dimension
            tensor_features = {}
            for key, value in features.items():
                if key in ['mfcc', 'chroma']:  # Only use features expected by model
                    # Pad or truncate to expected size
                    if key == 'mfcc':
                        target_shape = (20, 500)
                    elif key == 'chroma':
                        target_shape = (12, 500)
                    else:
                        continue
                    
                    # Pad or truncate
                    if value.shape[1] < target_shape[1]:
                        pad_width = target_shape[1] - value.shape[1]
                        value = np.pad(value, ((0, 0), (0, pad_width)), mode='constant')
                    elif value.shape[1] > target_shape[1]:
                        value = value[:, :target_shape[1]]
                    
                    tensor_features[key] = torch.FloatTensor(value).unsqueeze(0)  # Add batch dimension
            
            # Create dummy image (required by model but not used for audio-only)
            dummy_image = torch.zeros(1, 3, 224, 224)
            
            return {'image': dummy_image, 'audio_features': tensor_features}
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {str(e)}")
            raise
    
    def _predict_single(self, features: Dict) -> Tuple[int, float, float]:
        """Make single prediction"""
        start_time = time.time()
        
        with torch.no_grad():
            # Move to device
            img = features['image'].to(self.device)
            audio_features = {k: v.to(self.device) for k, v in features['audio_features'].items()}
            
            # Forward pass
            outputs = self.model(img, audio_features)
            probabilities = torch.softmax(outputs, dim=1)
            
            # Get prediction and confidence
            confidence, prediction = torch.max(probabilities, dim=1)
            
            inference_time = time.time() - start_time
            
            return int(prediction.cpu().item()), float(confidence.cpu().item()), inference_time
    
    def _get_probabilities(self, features: Dict) -> np.ndarray:
        """Get full probability distribution"""
        with torch.no_grad():
            img = features['image'].to(self.device)
            audio_features = {k: v.to(self.device) for k, v in features['audio_features'].items()}
            
            outputs = self.model(img, audio_features)
            probabilities = torch.softmax(outputs, dim=1)
            
            return probabilities.cpu().numpy()[0]
    
    def _update_inference_time(self, new_time: float):
        """Update running average of inference time"""
        if self.stats['successful_predictions'] == 1:
            self.stats['average_inference_time'] = new_time
        else:
            alpha = 0.1  # Smoothing factor
            self.stats['average_inference_time'] = (
                alpha * new_time + 
                (1 - alpha) * self.stats['average_inference_time']
            )
    
    def run(self, host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
        """Run the API server"""
        logger.info(f"Starting COVID-19 Detection API on {host}:{port}")
        logger.info(f"Model: {self.model_type} on {self.device}")
        self.app.run(host=host, port=port, debug=debug)


class ModelManager:
    """Utility class for managing multiple models"""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
    
    def load_model(self, name: str, model_path: str, model_type: str, device: str = 'cpu'):
        """Load and register a model"""
        try:
            if model_type == 'student':
                model = OptimizedStudentModel(
                    num_classes=2,
                    img_backbone='mobilenet_v3_large',
                    audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
                )
            elif model_type == 'teacher':
                model = HighPerformanceTeacherModel(
                    num_classes=2,
                    img_backbone='efficientnet_b4',
                    audio_feature_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
                )
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            # Load state dict
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=device)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
            
            model.eval()
            model = model.to(device)
            
            self.models[name] = {
                'model': model,
                'type': model_type,
                'device': device,
                'path': model_path
            }
            
            logger.info(f"Model '{name}' loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model '{name}': {str(e)}")
            return False
    
    def set_current_model(self, name: str):
        """Set the current active model"""
        if name in self.models:
            self.current_model = name
            logger.info(f"Current model set to '{name}'")
            return True
        else:
            logger.error(f"Model '{name}' not found")
            return False
    
    def get_current_model(self):
        """Get the current active model"""
        if self.current_model and self.current_model in self.models:
            return self.models[self.current_model]['model']
        return None
    
    def list_models(self):
        """List all loaded models"""
        return list(self.models.keys())


def create_api_from_config(config_path: str) -> COVID19DetectionAPI:
    """Create API from configuration file"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return COVID19DetectionAPI(
        model_path=config['model_path'],
        model_type=config.get('model_type', 'student'),
        device=config.get('device', 'cpu'),
        confidence_threshold=config.get('confidence_threshold', 0.5)
    )


def main():
    """Main function to run the API"""
    import argparse
    
    parser = argparse.ArgumentParser(description='COVID-19 Detection API')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--model_type', type=str, default='student',
                       choices=['student', 'teacher'],
                       help='Type of model to load')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device for inference')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port to bind to')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                       help='Confidence threshold for predictions')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Create and run API
    api = COVID19DetectionAPI(
        model_path=args.model_path,
        model_type=args.model_type,
        device=args.device,
        confidence_threshold=args.confidence_threshold
    )
    
    api.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()