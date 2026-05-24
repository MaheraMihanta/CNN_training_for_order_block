"""
CNN Model Architecture for Order Block Visual Recognition
Scalable design to support multiple visual recognition tasks
"""

import sys
from pathlib import Path
from typing import Tuple, Optional, Dict, List
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers, callbacks
    from tensorflow.keras.applications import EfficientNetB0, ResNet50V2
except ImportError:
    print("TensorFlow not installed. Install with: pip install tensorflow")
    tf = None

logger = logging.getLogger(__name__)


class BaseVisualRecognitionModel:
    """Base class for visual recognition models - enables scalability"""
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 3,
                 model_name: str = "base_model"):
        """
        Args:
            input_shape: Input image shape (height, width, channels)
            num_classes: Number of output classes
            model_name: Name for the model
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_name = model_name
        self.model = None
        
        logger.info(f"Initialized {model_name}: input_shape={input_shape}, num_classes={num_classes}")
    
    def build(self):
        """Build the model architecture - to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement build()")
    
    def compile_model(self, 
                     learning_rate: float = 0.001,
                     loss: str = 'categorical_crossentropy',
                     metrics: List[str] = None):
        """
        Compile the model
        
        Args:
            learning_rate: Learning rate for optimizer
            loss: Loss function
            metrics: List of metrics to track
        """
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall']
        
        optimizer = optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        logger.info(f"Model compiled: lr={learning_rate}, loss={loss}")
    
    def summary(self):
        """Print model summary"""
        if self.model:
            self.model.summary()
        else:
            logger.warning("Model not built yet")
    
    def save(self, filepath: str):
        """Save model to file"""
        if self.model:
            self.model.save(filepath)
            logger.info(f"Model saved to {filepath}")
        else:
            logger.error("No model to save")
    
    def load(self, filepath: str):
        """Load model from file"""
        self.model = keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
    
    def predict(self, images):
        """Make predictions"""
        if self.model:
            return self.model.predict(images)
        else:
            logger.error("Model not built yet")
            return None


class OrderBlockCNN(BaseVisualRecognitionModel):
    """CNN for Order Block validation - Custom architecture"""
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 3):
        super().__init__(input_shape, num_classes, "OrderBlockCNN")
    
    def build(self):
        """Build custom CNN architecture"""
        logger.info("Building OrderBlockCNN architecture...")
        
        inputs = layers.Input(shape=self.input_shape, name='input_image')
        
        # Block 1
        x = layers.Conv2D(32, (3, 3), padding='same', name='conv1_1')(inputs)
        x = layers.BatchNormalization(name='bn1_1')(x)
        x = layers.Activation('relu', name='relu1_1')(x)
        x = layers.Conv2D(32, (3, 3), padding='same', name='conv1_2')(x)
        x = layers.BatchNormalization(name='bn1_2')(x)
        x = layers.Activation('relu', name='relu1_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool1')(x)
        x = layers.Dropout(0.25, name='dropout1')(x)
        
        # Block 2
        x = layers.Conv2D(64, (3, 3), padding='same', name='conv2_1')(x)
        x = layers.BatchNormalization(name='bn2_1')(x)
        x = layers.Activation('relu', name='relu2_1')(x)
        x = layers.Conv2D(64, (3, 3), padding='same', name='conv2_2')(x)
        x = layers.BatchNormalization(name='bn2_2')(x)
        x = layers.Activation('relu', name='relu2_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool2')(x)
        x = layers.Dropout(0.25, name='dropout2')(x)
        
        # Block 3
        x = layers.Conv2D(128, (3, 3), padding='same', name='conv3_1')(x)
        x = layers.BatchNormalization(name='bn3_1')(x)
        x = layers.Activation('relu', name='relu3_1')(x)
        x = layers.Conv2D(128, (3, 3), padding='same', name='conv3_2')(x)
        x = layers.BatchNormalization(name='bn3_2')(x)
        x = layers.Activation('relu', name='relu3_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool3')(x)
        x = layers.Dropout(0.25, name='dropout3')(x)
        
        # Block 4
        x = layers.Conv2D(256, (3, 3), padding='same', name='conv4_1')(x)
        x = layers.BatchNormalization(name='bn4_1')(x)
        x = layers.Activation('relu', name='relu4_1')(x)
        x = layers.Conv2D(256, (3, 3), padding='same', name='conv4_2')(x)
        x = layers.BatchNormalization(name='bn4_2')(x)
        x = layers.Activation('relu', name='relu4_2')(x)
        x = layers.MaxPooling2D((2, 2), name='pool4')(x)
        x = layers.Dropout(0.25, name='dropout4')(x)
        
        # Global pooling and dense layers
        x = layers.GlobalAveragePooling2D(name='global_pool')(x)
        x = layers.Dense(256, name='fc1')(x)
        x = layers.BatchNormalization(name='bn_fc1')(x)
        x = layers.Activation('relu', name='relu_fc1')(x)
        x = layers.Dropout(0.5, name='dropout_fc1')(x)
        
        x = layers.Dense(128, name='fc2')(x)
        x = layers.BatchNormalization(name='bn_fc2')(x)
        x = layers.Activation('relu', name='relu_fc2')(x)
        x = layers.Dropout(0.3, name='dropout_fc2')(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax', name='output')(x)
        
        self.model = models.Model(inputs=inputs, outputs=outputs, name=self.model_name)
        
        logger.info("OrderBlockCNN architecture built successfully")
        return self.model


class OrderBlockEfficientNet(BaseVisualRecognitionModel):
    """Transfer learning with EfficientNetB0"""
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 3,
                 freeze_base: bool = True):
        super().__init__(input_shape, num_classes, "OrderBlockEfficientNet")
        self.freeze_base = freeze_base
    
    def build(self):
        """Build model with EfficientNetB0 base"""
        logger.info("Building OrderBlockEfficientNet architecture...")
        
        # Load pre-trained EfficientNetB0
        base_model = EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape
        )
        
        # Freeze base model if specified
        if self.freeze_base:
            base_model.trainable = False
            logger.info("Base model frozen")
        else:
            logger.info("Base model trainable")
        
        # Build model
        inputs = layers.Input(shape=self.input_shape, name='input_image')
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D(name='global_pool')(x)
        x = layers.Dense(256, activation='relu', name='fc1')(x)
        x = layers.Dropout(0.5, name='dropout1')(x)
        x = layers.Dense(128, activation='relu', name='fc2')(x)
        x = layers.Dropout(0.3, name='dropout2')(x)
        outputs = layers.Dense(self.num_classes, activation='softmax', name='output')(x)
        
        self.model = models.Model(inputs=inputs, outputs=outputs, name=self.model_name)
        
        logger.info("OrderBlockEfficientNet architecture built successfully")
        return self.model
    
    def unfreeze_base(self, num_layers: Optional[int] = None):
        """
        Unfreeze base model for fine-tuning
        
        Args:
            num_layers: Number of layers to unfreeze from the end. If None, unfreeze all
        """
        base_model = self.model.layers[1]  # EfficientNet base
        
        if num_layers is None:
            base_model.trainable = True
            logger.info("All base layers unfrozen")
        else:
            # Freeze all layers first
            base_model.trainable = True
            for layer in base_model.layers[:-num_layers]:
                layer.trainable = False
            logger.info(f"Last {num_layers} base layers unfrozen")


class OrderBlockResNet(BaseVisualRecognitionModel):
    """Transfer learning with ResNet50V2"""
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 3,
                 freeze_base: bool = True):
        super().__init__(input_shape, num_classes, "OrderBlockResNet")
        self.freeze_base = freeze_base
    
    def build(self):
        """Build model with ResNet50V2 base"""
        logger.info("Building OrderBlockResNet architecture...")
        
        # Load pre-trained ResNet50V2
        base_model = ResNet50V2(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape
        )
        
        # Freeze base model if specified
        if self.freeze_base:
            base_model.trainable = False
            logger.info("Base model frozen")
        
        # Build model
        inputs = layers.Input(shape=self.input_shape, name='input_image')
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D(name='global_pool')(x)
        x = layers.Dense(512, activation='relu', name='fc1')(x)
        x = layers.Dropout(0.5, name='dropout1')(x)
        x = layers.Dense(256, activation='relu', name='fc2')(x)
        x = layers.Dropout(0.3, name='dropout2')(x)
        outputs = layers.Dense(self.num_classes, activation='softmax', name='output')(x)
        
        self.model = models.Model(inputs=inputs, outputs=outputs, name=self.model_name)
        
        logger.info("OrderBlockResNet architecture built successfully")
        return self.model


class ModelFactory:
    """Factory for creating visual recognition models - enables easy scalability"""
    
    @staticmethod
    def create_model(model_type: str, 
                    input_shape: Tuple[int, int, int] = (224, 224, 3),
                    num_classes: int = 3,
                    **kwargs) -> BaseVisualRecognitionModel:
        """
        Create a model instance
        
        Args:
            model_type: Type of model ('cnn', 'efficientnet', 'resnet')
            input_shape: Input image shape
            num_classes: Number of output classes
            **kwargs: Additional arguments for specific models
            
        Returns:
            Model instance
        """
        model_type = model_type.lower()
        
        if model_type == 'cnn':
            model = OrderBlockCNN(input_shape, num_classes)
        elif model_type == 'efficientnet':
            model = OrderBlockEfficientNet(input_shape, num_classes, **kwargs)
        elif model_type == 'resnet':
            model = OrderBlockResNet(input_shape, num_classes, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model.build()
        return model
    
    @staticmethod
    def list_available_models() -> List[str]:
        """List all available model types"""
        return ['cnn', 'efficientnet', 'resnet']


def create_training_callbacks(model_dir: str, 
                              patience: int = 10,
                              min_delta: float = 0.001) -> List[callbacks.Callback]:
    """
    Create standard training callbacks
    
    Args:
        model_dir: Directory to save models
        patience: Patience for early stopping
        min_delta: Minimum change for early stopping
        
    Returns:
        List of callbacks
    """
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    
    callback_list = [
        # Early stopping
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Model checkpoint
        callbacks.ModelCheckpoint(
            filepath=f"{model_dir}/best_model.h5",
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # TensorBoard
        callbacks.TensorBoard(
            log_dir=f"{model_dir}/logs",
            histogram_freq=1
        ),
        
        # CSV logger
        callbacks.CSVLogger(
            filename=f"{model_dir}/training_log.csv"
        )
    ]
    
    return callback_list


def test_models():
    """Test function for model architectures"""
    print("Testing model architectures...")
    
    # Test custom CNN
    print("\n1. Testing OrderBlockCNN...")
    cnn_model = ModelFactory.create_model('cnn')
    cnn_model.summary()
    print(f"Total parameters: {cnn_model.model.count_params():,}")
    
    # Test EfficientNet
    print("\n2. Testing OrderBlockEfficientNet...")
    eff_model = ModelFactory.create_model('efficientnet', freeze_base=True)
    eff_model.summary()
    print(f"Total parameters: {eff_model.model.count_params():,}")
    
    # Test ResNet
    print("\n3. Testing OrderBlockResNet...")
    res_model = ModelFactory.create_model('resnet', freeze_base=True)
    res_model.summary()
    print(f"Total parameters: {res_model.model.count_params():,}")
    
    print("\nAll models tested successfully!")


if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if tf is None:
        print("TensorFlow not available. Please install it to test models.")
    else:
        test_models()

# Made with Bob
