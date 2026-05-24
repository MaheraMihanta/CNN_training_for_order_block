# MT5 Integration with CNN Visual Recognition

Complete integration of Order Block detection with MetaTrader 5 and CNN-based visual validation.

## 📁 Project Structure

```
mt5_integration/
├── core/
│   └── data_structures.py          # Shared data structures (Candle, OrderBlock, etc.)
├── cnn/
│   ├── chart_generator.py          # Generate chart images for CNN
│   ├── cnn_data_preparation.py     # Automatic data annotation and preparation
│   ├── cnn_model.py                # Scalable CNN architectures
│   ├── cnn_training.py             # Training script for AMD Cloud
│   └── models/                     # Trained model storage
├── data/
│   ├── train/                      # Training data (VALID/NEUTRAL/INVALID)
│   ├── validation/                 # Validation data
│   └── test/                       # Test data
├── models/                         # Saved models
├── logs/                           # Runtime logs
├── mt5_websocket_server.py         # WebSocket server for MT5 communication
└── README.md                       # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_mt5.txt
```

### 2. Prepare Training Data

```bash
# Generate training data with automatic annotation
python mt5_integration/cnn/cnn_data_preparation.py
```

This will:
- Load only the M15 historical file (`data_2020_2024_M15.xlsx`)
- Detect Order Blocks automatically with the impulse-2 imbalance gap
- Search for the first candle that retouches the OB zone
- Generate chart images (224x224)
- Annotate the CNN target as wick-only retest state:
  - `VALID`: first retouch is made by wick only
  - `INVALID`: first retouch has body/open/close inside the OB zone
  - `NEUTRAL`: no retouch inside the configured search window
- Split into train/validation/test (70/15/15)
- Balance classes by default
- Save to `mt5_integration/data/`

Useful options:

```bash
# Small preview dataset
python mt5_integration/cnn/cnn_data_preparation.py \
    --output-dir mt5_integration/data_preview \
    --max-samples-per-label 5

# Keep the natural class distribution instead of balancing
python mt5_integration/cnn/cnn_data_preparation.py --no-balance
```

### 2b. Offline Visual Inspection

```bash
python mt5_integration/cnn/offline_retest_visualizer.py \
    --output-html mt5_integration/logs/offline_retest_report.html \
    --limit 20 \
    --label ALL
```

The report shows M15 candles, the OB zone, and the first retouch candle in a
static Bokeh HTML file.

### 3. Train CNN Model

#### Local Training (for testing)

```bash
python mt5_integration/cnn/cnn_training.py \
    --data_dir mt5_integration/data \
    --output_dir mt5_integration/models/training_output \
    --model_type cnn \
    --epochs 100 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --augmentation
```

#### AMD Cloud Training (recommended)

1. **Prepare training package:**

```bash
# Create package with data and scripts
cd mt5_integration
zip -r training_package.zip data/ cnn/ core/ requirements_mt5.txt
```

2. **Upload to AMD Cloud:**

```bash
# Upload via AMD Cloud CLI or web interface
amd-cloud upload training_package.zip
```

3. **Run training on AMD Cloud:**

```bash
# SSH into AMD Cloud instance
ssh user@amd-cloud-instance

# Extract package
unzip training_package.zip

# Install dependencies
pip install -r requirements_mt5.txt

# Run training with ROCm GPU acceleration
export ROCM_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0

python cnn/cnn_training.py \
    --data_dir data \
    --output_dir models/training_output \
    --model_type efficientnet \
    --epochs 100 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --augmentation \
    --freeze_base
```

4. **Download trained model:**

```bash
# Download from AMD Cloud
amd-cloud download models/training_output/final_model
```

### 4. Start WebSocket Server

```bash
python mt5_integration/mt5_websocket_server.py
```

Server will listen on `localhost:8080` for MT5 connections.

### 5. Configure MT5 Expert Advisor

Place `websockets.mq5` in your MT5 `Experts` folder and configure:

```mql5
// In websockets.mq5
string serverAddress = "localhost";
int serverPort = 8080;
```

## 📊 CNN Model Architectures

### Available Models

1. **OrderBlockCNN** (Custom architecture)
   - 4 convolutional blocks
   - Batch normalization
   - Dropout regularization
   - ~2M parameters
   - Best for: Fast inference, limited data

2. **OrderBlockEfficientNet** (Transfer learning)
   - EfficientNetB0 base
   - Pre-trained on ImageNet
   - ~5M parameters
   - Best for: High accuracy, more data

3. **OrderBlockResNet** (Transfer learning)
   - ResNet50V2 base
   - Pre-trained on ImageNet
   - ~25M parameters
   - Best for: Maximum accuracy, large datasets

### Model Selection

```python
from mt5_integration.cnn.cnn_model import ModelFactory

# Create custom CNN
model = ModelFactory.create_model('cnn')

# Create EfficientNet with frozen base
model = ModelFactory.create_model('efficientnet', freeze_base=True)

# Create ResNet
model = ModelFactory.create_model('resnet', freeze_base=True)
```

## 🎯 Automatic Annotation Logic

The system automatically labels Order Blocks based on the first retouch:

```python
# Bullish OB: lower wick touches the zone, body remains above it.
# Bearish OB: upper wick touches the zone, body remains below it.

if first_touch_is_wick_only:
    label = 'VALID'
elif first_touch_enters_zone_with_body_or_close:
    label = 'INVALID'
else:
    label = 'NEUTRAL'
```

## 🔧 Configuration

### Data Preparation Config

```python
config = {
    'data_dir': 'Final_version_AI_Hackathon-main',
    'output_dir': 'mt5_integration/data',
    'image_size': (224, 224),
    'lookback_candles': 80,      # Candles shown before the decision candle
    'retest_lookforward_candles': 96,  # Use 0 to search until file end
    'train_ratio': 0.7,
    'val_ratio': 0.15
}
```

### Training Config

```python
config = {
    'model_type': 'efficientnet',  # 'cnn', 'efficientnet', 'resnet'
    'epochs': 100,
    'batch_size': 32,
    'learning_rate': 0.001,
    'early_stopping_patience': 10,
    'augmentation': True,
    'freeze_base': True  # For transfer learning
}
```

## 📈 Expected Performance

### Target Metrics

- **Accuracy**: > 75%
- **Precision**: > 70%
- **Recall**: > 70%
- **F1-Score**: > 70%

### Training Time

- **Custom CNN**: ~2-3 hours (100 epochs, GPU)
- **EfficientNet**: ~3-4 hours (100 epochs, GPU)
- **ResNet**: ~4-5 hours (100 epochs, GPU)

### Inference Time

- **Per prediction**: < 100ms
- **Batch (32 images)**: < 500ms

## 🔌 WebSocket Protocol

### Messages from MT5 to Python

```
# Tick data
TICK;EURUSD;1234567890;1.0850;1.0852;1.0851;2

# Bar open
BAR_OPEN;EURUSD;M5;1234567890;1.0850;1.0855;1.0848;1.0853;1000

# Bar close
BAR_CLOSE;EURUSD;M5;1234567890;1.0850;1.0855;1.0848;1.0853;1000

# Bit trame (multiple timeframes)
2;session_12345
```

### Messages from Python to MT5

```
# Trading signal
SIGNAL;BUY;EURUSD;1.0850;1.0840;1.0870;0.01

# Status
STATUS;OK;Ready for trading
STATUS;ERROR;Model not loaded
```

## 🧪 Testing

### Test Chart Generator

```bash
python mt5_integration/cnn/chart_generator.py
```

Generates test images: `test_chart_*.png`

### Test Data Preparation

```bash
# Dry run (first 100 candles only)
python -c "
from mt5_integration.cnn.cnn_data_preparation import CNNDataPreparation
prep = CNNDataPreparation()
df = prep.load_historical_data()
print(f'Loaded {len(df)} candles')
"
```

### Test WebSocket Server

```bash
# Terminal 1: Start server
python mt5_integration/mt5_websocket_server.py

# Terminal 2: Test with wscat
wscat -c ws://localhost:8080
> TICK;EURUSD;1234567890;1.0850;1.0852;1.0851;2
```

## 📝 Logging

All operations are logged to:

- **Console**: INFO level
- **Files**: 
  - `mt5_integration/logs/trades.jsonl` - Trade executions
  - `mt5_integration/logs/signals.jsonl` - Trading signals
  - `mt5_integration/logs/cnn_predictions.jsonl` - CNN predictions

## 🔄 Scalability

### Adding New Visual Recognition Models

1. Create new model class in `cnn/models/`:

```python
from mt5_integration.cnn.cnn_model import BaseVisualRecognitionModel

class MyCustomModel(BaseVisualRecognitionModel):
    def build(self):
        # Define architecture
        pass
```

2. Register in `ModelFactory`:

```python
# In cnn_model.py
if model_type == 'my_custom':
    model = MyCustomModel(input_shape, num_classes)
```

3. Use in training:

```bash
python cnn/cnn_training.py --model_type my_custom
```

### Adding New Symbols

1. Collect historical data
2. Run data preparation
3. Train symbol-specific model (optional)
4. Update MT5 EA to send data for new symbol

### Adding New Timeframes

1. Update `mt5_websocket_server.py` timeframe map
2. Update MT5 EA to send new timeframe data
3. Test with historical data

## 🐛 Troubleshooting

### Issue: No data files found

**Solution**: Ensure historical data is in correct directory:
```bash
ls Final_version_AI_Hackathon-main/Données_historiques_XAUUSD_fusion_markets/*M15*.xlsx
```

### Issue: TensorFlow not found

**Solution**: Install TensorFlow:
```bash
pip install tensorflow>=2.13.0
```

### Issue: WebSocket connection refused

**Solution**: Check if server is running:
```bash
netstat -an | grep 8080
```

### Issue: Low CNN accuracy

**Solutions**:
1. Increase training data
2. Use data augmentation
3. Try transfer learning (EfficientNet/ResNet)
4. Adjust the retest search window (`--retest-lookforward-candles`, or `0` for no cap)
5. Keep the default balanced dataset, or inspect the natural distribution with `--no-balance`

## 📚 Additional Resources

- [TensorFlow Documentation](https://www.tensorflow.org/guide)
- [AMD ROCm Documentation](https://rocmdocs.amd.com/)
- [MetaTrader 5 Python API](https://www.mql5.com/en/docs/python_metatrader5)
- [WebSocket Protocol](https://websockets.readthedocs.io/)

## 🤝 Support

For issues or questions:
1. Check `.bob/rules.md` for project guidelines
2. Check `.bob/skills.md` for technical details
3. Review logs in `mt5_integration/logs/`

## 📄 License

This project is part of the Order Block Detection Trading System.
