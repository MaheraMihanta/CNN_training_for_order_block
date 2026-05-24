"""
CNN Training Script for AMD Cloud
Trains visual recognition models on prepared data
"""

import sys
import os
import argparse
import json
from pathlib import Path
from typing import Tuple, Dict
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

try:
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install tensorflow numpy scikit-learn matplotlib seaborn")
    sys.exit(1)

from mt5_integration.cnn.cnn_model import ModelFactory, create_training_callbacks

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataGenerator(keras.utils.Sequence):
    """Custom data generator for loading images from disk"""
    
    def __init__(self, 
                 data_dir: str,
                 split: str,
                 batch_size: int = 32,
                 shuffle: bool = True,
                 augment: bool = False):
        """
        Args:
            data_dir: Root data directory
            split: 'train', 'validation', or 'test'
            batch_size: Batch size
            shuffle: Whether to shuffle data
            augment: Whether to apply data augmentation
        """
        self.data_dir = Path(data_dir) / split
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        
        # Load file paths and labels
        self.samples = []
        self.label_map = {'INVALID': 0, 'NEUTRAL': 1, 'VALID': 2}
        
        for label_name, label_idx in self.label_map.items():
            label_dir = self.data_dir / label_name
            if label_dir.exists():
                for file_path in label_dir.glob('*.npy'):
                    self.samples.append((str(file_path), label_idx))
        
        logger.info(f"Loaded {len(self.samples)} samples from {split}")
        
        # Shuffle if needed
        if self.shuffle:
            np.random.shuffle(self.samples)
        
        # Data augmentation
        if self.augment:
            self.augmentation = keras.Sequential([
                keras.layers.RandomFlip("horizontal"),
                keras.layers.RandomRotation(0.02),  # ±5 degrees
                keras.layers.RandomZoom(0.1),
                keras.layers.RandomTranslation(0.05, 0.05),
            ])
        else:
            self.augmentation = None
    
    def __len__(self):
        """Number of batches per epoch"""
        return int(np.ceil(len(self.samples) / self.batch_size))
    
    def __getitem__(self, idx):
        """Get batch at index"""
        batch_samples = self.samples[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        # Load images and labels
        images = []
        labels = []
        
        for file_path, label in batch_samples:
            # Load image
            img = np.load(file_path)
            
            # Apply augmentation if enabled
            if self.augmentation is not None:
                img = self.augmentation(img, training=True)
            
            images.append(img)
            labels.append(label)
        
        # Convert to arrays
        X = np.array(images, dtype=np.float32)
        y = keras.utils.to_categorical(labels, num_classes=3)
        
        return X, y
    
    def on_epoch_end(self):
        """Shuffle data at end of epoch"""
        if self.shuffle:
            np.random.shuffle(self.samples)
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get distribution of classes"""
        distribution = {'INVALID': 0, 'NEUTRAL': 0, 'VALID': 0}
        reverse_map = {v: k for k, v in self.label_map.items()}
        
        for _, label in self.samples:
            label_name = reverse_map[label]
            distribution[label_name] += 1
        
        return distribution


class CNNTrainer:
    """Main trainer class"""
    
    def __init__(self, config: Dict):
        """
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.model = None
        self.history = None
        
        # Create output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"CNNTrainer initialized with config: {config}")
    
    def prepare_data(self):
        """Prepare data generators"""
        logger.info("Preparing data generators...")
        
        self.train_gen = DataGenerator(
            data_dir=self.config['data_dir'],
            split='train',
            batch_size=self.config['batch_size'],
            shuffle=True,
            augment=self.config['augmentation']
        )
        
        self.val_gen = DataGenerator(
            data_dir=self.config['data_dir'],
            split='validation',
            batch_size=self.config['batch_size'],
            shuffle=False,
            augment=False
        )
        
        self.test_gen = DataGenerator(
            data_dir=self.config['data_dir'],
            split='test',
            batch_size=self.config['batch_size'],
            shuffle=False,
            augment=False
        )
        
        # Log class distributions
        train_distribution = self.train_gen.get_class_distribution()
        val_distribution = self.val_gen.get_class_distribution()
        test_distribution = self.test_gen.get_class_distribution()
        logger.info(f"Train distribution: {train_distribution}")
        logger.info(f"Validation distribution: {val_distribution}")
        logger.info(f"Test distribution: {test_distribution}")
        self._validate_data_distribution(train_distribution, val_distribution, test_distribution)

    def _validate_data_distribution(
        self,
        train_distribution: Dict[str, int],
        val_distribution: Dict[str, int],
        test_distribution: Dict[str, int],
    ):
        """Fail early when generated data cannot support 3-class training."""
        missing_train = [label for label, count in train_distribution.items() if count == 0]
        if missing_train:
            raise ValueError(
                "Training data is missing classes "
                f"{missing_train}. Regenerate data with cnn_data_preparation.py."
            )

        if not self.val_gen.samples:
            raise ValueError("Validation split is empty. Regenerate data with a larger sample count.")
        if not self.test_gen.samples:
            raise ValueError("Test split is empty. Regenerate data with a larger sample count.")

        missing_eval = {
            'validation': [label for label, count in val_distribution.items() if count == 0],
            'test': [label for label, count in test_distribution.items() if count == 0],
        }
        for split, labels in missing_eval.items():
            if labels:
                logger.warning("%s split is missing classes: %s", split, labels)
    
    def build_model(self):
        """Build and compile model"""
        logger.info(f"Building model: {self.config['model_type']}")
        
        self.model = ModelFactory.create_model(
            model_type=self.config['model_type'],
            input_shape=tuple(self.config['input_shape']),
            num_classes=3,
            freeze_base=self.config.get('freeze_base', True)
        )
        
        self.model.compile_model(
            learning_rate=self.config['learning_rate'],
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model.summary()
    
    def train(self):
        """Train the model"""
        logger.info("Starting training...")
        
        callbacks_list = create_training_callbacks(
            model_dir=str(self.output_dir),
            patience=self.config['early_stopping_patience'],
            min_delta=0.001
        )
        
        self.history = self.model.model.fit(
            self.train_gen,
            validation_data=self.val_gen,
            epochs=self.config['epochs'],
            callbacks=callbacks_list,
            verbose=1
        )
        
        logger.info("Training complete!")
    
    def evaluate(self):
        """Evaluate model on test set"""
        logger.info("Evaluating model on test set...")
        
        # Get predictions
        y_true = []
        y_pred = []
        
        for i in range(len(self.test_gen)):
            X, y = self.test_gen[i]
            predictions = self.model.model.predict(X, verbose=0)
            
            y_true.extend(np.argmax(y, axis=1))
            y_pred.extend(np.argmax(predictions, axis=1))
        
        # Classification report
        class_names = ['INVALID', 'NEUTRAL', 'VALID']
        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=class_names,
            zero_division=0,
        )
        logger.info(f"\nClassification Report:\n{report}")
        
        # Save report
        with open(self.output_dir / 'classification_report.txt', 'w') as f:
            f.write(report)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        self._plot_confusion_matrix(cm, class_names)
        
        # Calculate metrics
        test_loss, test_acc, test_prec, test_rec = self.model.model.evaluate(
            self.test_gen, verbose=0
        )
        
        metrics = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_acc),
            'test_precision': float(test_prec),
            'test_recall': float(test_rec)
        }
        
        logger.info(f"Test metrics: {metrics}")
        
        return metrics
    
    def _plot_confusion_matrix(self, cm, class_names):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'confusion_matrix.png', dpi=300)
        plt.close()
        logger.info("Confusion matrix saved")
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            logger.warning("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Train')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Train')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_history.png', dpi=300)
        plt.close()
        logger.info("Training history plot saved")
    
    def save_model(self):
        """Save final model"""
        model_path = self.output_dir / 'final_model'
        self.model.save(str(model_path))
        logger.info(f"Model saved to {model_path}")
        
        # Also save in ONNX format for broader compatibility
        try:
            import tf2onnx
            spec = (tf.TensorSpec(
                (None,) + tuple(self.config['input_shape']), 
                tf.float32, 
                name="input"
            ),)
            onnx_path = self.output_dir / 'final_model.onnx'
            model_proto, _ = tf2onnx.convert.from_keras(
                self.model.model, 
                input_signature=spec,
                output_path=str(onnx_path)
            )
            logger.info(f"ONNX model saved to {onnx_path}")
        except ImportError:
            logger.warning("tf2onnx not installed, skipping ONNX export")
    
    def save_config(self, metrics: Dict):
        """Save training configuration and results"""
        config_with_results = {
            **self.config,
            'test_metrics': metrics,
            'model_path': str(self.output_dir / 'final_model')
        }
        
        config_path = self.output_dir / 'training_config.json'
        with open(config_path, 'w') as f:
            json.dump(config_with_results, f, indent=2)
        
        logger.info(f"Configuration saved to {config_path}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train CNN for Order Block recognition')
    parser.add_argument('--data_dir', type=str, default='mt5_integration/data',
                       help='Data directory')
    parser.add_argument('--output_dir', type=str, default='mt5_integration/models/training_output',
                       help='Output directory for models and logs')
    parser.add_argument('--model_type', type=str, default='cnn',
                       choices=['cnn', 'efficientnet', 'resnet'],
                       help='Model architecture')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--augmentation', action='store_true',
                       help='Enable data augmentation')
    parser.add_argument('--freeze_base', action='store_true',
                       help='Freeze base model (for transfer learning)')
    
    args = parser.parse_args()
    
    # Create configuration
    config = {
        'data_dir': args.data_dir,
        'output_dir': args.output_dir,
        'model_type': args.model_type,
        'input_shape': [224, 224, 3],
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'early_stopping_patience': args.early_stopping_patience,
        'augmentation': args.augmentation,
        'freeze_base': args.freeze_base
    }
    
    logger.info("=" * 80)
    logger.info("CNN Training for Order Block Recognition")
    logger.info("=" * 80)
    logger.info(f"Configuration: {json.dumps(config, indent=2)}")
    
    # Initialize trainer
    trainer = CNNTrainer(config)
    
    # Prepare data
    trainer.prepare_data()
    
    # Build model
    trainer.build_model()
    
    # Train
    trainer.train()
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate
    metrics = trainer.evaluate()
    
    # Save model
    trainer.save_model()
    
    # Save configuration
    trainer.save_config(metrics)
    
    logger.info("=" * 80)
    logger.info("Training complete!")
    logger.info(f"Results saved to: {config['output_dir']}")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()

# Made with Bob
