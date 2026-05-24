# AMD Cloud Deployment Guide

Complete guide for training CNN models on AMD Cloud with ROCm GPU acceleration.

## 📋 Prerequisites

- AMD Cloud account with GPU instance access
- SSH access to AMD Cloud instance
- AMD ROCm installed on instance (usually pre-configured)

## 🚀 Deployment Steps

### Step 1: Prepare Training Package Locally

```bash
# Navigate to project root
cd e:/PROJET/Order_block_detecting

# Generate training data (if not already done)
python mt5_integration/cnn/cnn_data_preparation.py

# Create deployment package
cd mt5_integration
tar -czf training_package.tar.gz \
    data/ \
    cnn/ \
    core/ \
    ../requirements_mt5.txt

# Verify package
ls -lh training_package.tar.gz
```

Expected package size: 500MB - 2GB (depending on data size)

### Step 2: Upload to AMD Cloud

#### Option A: Using SCP

```bash
# Upload package
scp training_package.tar.gz user@amd-cloud-instance:/home/user/

# Verify upload
ssh user@amd-cloud-instance "ls -lh /home/user/training_package.tar.gz"
```

#### Option B: Using AMD Cloud CLI

```bash
# Install AMD Cloud CLI (if not installed)
pip install amd-cloud-cli

# Login
amd-cloud login

# Upload
amd-cloud upload training_package.tar.gz --destination /workspace/
```

#### Option C: Using Cloud Storage

```bash
# Upload to S3/Azure/GCS
aws s3 cp training_package.tar.gz s3://your-bucket/

# Download on AMD Cloud instance
ssh user@amd-cloud-instance
aws s3 cp s3://your-bucket/training_package.tar.gz .
```

### Step 3: Setup AMD Cloud Environment

```bash
# SSH into AMD Cloud instance
ssh user@amd-cloud-instance

# Extract package
tar -xzf training_package.tar.gz
cd mt5_integration

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r ../requirements_mt5.txt

# Verify ROCm installation
rocm-smi

# Verify TensorFlow with ROCm
python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__); print('GPU available:', tf.config.list_physical_devices('GPU'))"
```

Expected output:
```
TensorFlow version: 2.13.0
GPU available: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

### Step 4: Configure Training

Create training configuration file:

```bash
cat > training_config.json << EOF
{
  "data_dir": "data",
  "output_dir": "models/training_output",
  "model_type": "efficientnet",
  "input_shape": [224, 224, 3],
  "epochs": 100,
  "batch_size": 64,
  "learning_rate": 0.001,
  "early_stopping_patience": 10,
  "augmentation": true,
  "freeze_base": true
}
EOF
```

### Step 5: Run Training

#### Interactive Training (for testing)

```bash
# Set ROCm environment variables
export ROCM_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Run training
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

#### Background Training (recommended)

```bash
# Create training script
cat > train.sh << 'EOF'
#!/bin/bash
export ROCM_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0
export TF_FORCE_GPU_ALLOW_GROWTH=true

python cnn/cnn_training.py \
    --data_dir data \
    --output_dir models/training_output \
    --model_type efficientnet \
    --epochs 100 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --augmentation \
    --freeze_base \
    2>&1 | tee training.log
EOF

chmod +x train.sh

# Run in background with nohup
nohup ./train.sh &

# Monitor progress
tail -f training.log

# Or use screen/tmux
screen -S training
./train.sh
# Ctrl+A, D to detach
```

### Step 6: Monitor Training

#### Check GPU Usage

```bash
# Real-time GPU monitoring
watch -n 1 rocm-smi

# Or
rocm-smi -d 0 --showmeminfo vram
```

#### Check Training Progress

```bash
# View logs
tail -f training.log

# View TensorBoard (if port forwarding enabled)
tensorboard --logdir models/training_output/logs --host 0.0.0.0 --port 6006

# Access from local machine
# ssh -L 6006:localhost:6006 user@amd-cloud-instance
# Open browser: http://localhost:6006
```

#### Check Training Metrics

```bash
# View CSV log
cat models/training_output/training_log.csv | column -t -s,

# View last 10 epochs
tail -n 10 models/training_output/training_log.csv | column -t -s,
```

### Step 7: Evaluate Model

```bash
# After training completes, check results
cat models/training_output/classification_report.txt

# View confusion matrix
# Download and view locally:
# scp user@amd-cloud-instance:/home/user/mt5_integration/models/training_output/confusion_matrix.png .
```

### Step 8: Download Trained Model

#### Option A: Using SCP

```bash
# From local machine
scp -r user@amd-cloud-instance:/home/user/mt5_integration/models/training_output ./mt5_integration/models/
```

#### Option B: Using AMD Cloud CLI

```bash
amd-cloud download /workspace/mt5_integration/models/training_output --destination ./mt5_integration/models/
```

#### Option C: Package and Download

```bash
# On AMD Cloud instance
cd models
tar -czf trained_model.tar.gz training_output/

# Download
scp user@amd-cloud-instance:/home/user/mt5_integration/models/trained_model.tar.gz .

# Extract locally
tar -xzf trained_model.tar.gz
```

## 🔧 Optimization Tips

### 1. Batch Size Optimization

```bash
# Test different batch sizes to maximize GPU utilization
for bs in 32 64 128; do
    echo "Testing batch size: $bs"
    python cnn/cnn_training.py --batch_size $bs --epochs 1
done
```

### 2. Mixed Precision Training

```python
# Add to training script for faster training
import tensorflow as tf
tf.keras.mixed_precision.set_global_policy('mixed_float16')
```

### 3. Multi-GPU Training

```bash
# If multiple GPUs available
export HIP_VISIBLE_DEVICES=0,1

# Modify training script to use MirroredStrategy
python cnn/cnn_training_multi_gpu.py
```

### 4. Data Pipeline Optimization

```python
# In training script, optimize data loading
train_gen = DataGenerator(...).prefetch(tf.data.AUTOTUNE)
```

## 📊 Expected Training Times

### Single AMD MI100 GPU

| Model | Batch Size | Epochs | Time |
|-------|-----------|--------|------|
| Custom CNN | 64 | 100 | ~2 hours |
| EfficientNetB0 | 64 | 100 | ~3 hours |
| ResNet50V2 | 32 | 100 | ~5 hours |

### Performance Metrics

- **Throughput**: ~500-1000 images/second
- **GPU Utilization**: 80-95%
- **Memory Usage**: 8-16 GB VRAM

## 🐛 Troubleshooting

### Issue: ROCm not detected

```bash
# Check ROCm installation
rocm-smi

# If not found, install ROCm
sudo apt update
sudo apt install rocm-dkms rocm-libs

# Verify installation
/opt/rocm/bin/rocminfo
```

### Issue: TensorFlow not using GPU

```bash
# Check TensorFlow-ROCm installation
pip list | grep tensorflow

# Reinstall TensorFlow-ROCm
pip uninstall tensorflow
pip install tensorflow-rocm

# Verify GPU detection
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Issue: Out of memory

```bash
# Reduce batch size
python cnn/cnn_training.py --batch_size 16

# Enable memory growth
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Or modify training script:
# gpus = tf.config.list_physical_devices('GPU')
# for gpu in gpus:
#     tf.config.experimental.set_memory_growth(gpu, True)
```

### Issue: Training too slow

```bash
# Check GPU utilization
rocm-smi

# If low utilization:
# 1. Increase batch size
# 2. Enable mixed precision
# 3. Optimize data pipeline
# 4. Use multiple workers for data loading
```

### Issue: Connection timeout during upload

```bash
# Use rsync for resumable uploads
rsync -avz --progress training_package.tar.gz user@amd-cloud-instance:/home/user/

# Or split into smaller chunks
split -b 500M training_package.tar.gz package_part_
scp package_part_* user@amd-cloud-instance:/home/user/
# On remote: cat package_part_* > training_package.tar.gz
```

## 📈 Cost Optimization

### 1. Use Spot Instances

```bash
# Request spot instance (cheaper)
amd-cloud create-instance --type spot --gpu mi100
```

### 2. Auto-shutdown After Training

```bash
# Add to training script
cat >> train.sh << 'EOF'

# After training completes
echo "Training complete. Shutting down in 5 minutes..."
sleep 300
sudo shutdown -h now
EOF
```

### 3. Checkpoint and Resume

```python
# In training script, save checkpoints
callbacks = [
    keras.callbacks.ModelCheckpoint(
        'checkpoint_{epoch:02d}.h5',
        save_freq='epoch'
    )
]

# Resume from checkpoint
if os.path.exists('checkpoint_latest.h5'):
    model = keras.models.load_model('checkpoint_latest.h5')
```

## 🔐 Security Best Practices

1. **Use SSH keys** instead of passwords
2. **Encrypt sensitive data** before upload
3. **Delete data** after training completes
4. **Use private networks** for data transfer
5. **Monitor access logs** regularly

## 📝 Post-Training Checklist

- [ ] Training completed successfully
- [ ] Model accuracy > 75%
- [ ] Confusion matrix reviewed
- [ ] Model files downloaded
- [ ] Training logs saved
- [ ] GPU instance terminated
- [ ] Costs verified
- [ ] Model deployed locally
- [ ] Integration tested

## 🎯 Next Steps

After successful training:

1. **Test model locally**:
   ```bash
   python -c "
   from mt5_integration.cnn.cnn_model import ModelFactory
   model = ModelFactory.create_model('efficientnet')
   model.load('mt5_integration/models/training_output/final_model')
   print('Model loaded successfully')
   "
   ```

2. **Integrate with trading engine**:
   - Copy model to `mt5_integration/models/`
   - Update configuration
   - Test with historical data
   - Deploy to production

3. **Monitor performance**:
   - Track prediction accuracy
   - Log false positives/negatives
   - Retrain periodically with new data

## 📚 Additional Resources

- [AMD ROCm Documentation](https://rocmdocs.amd.com/)
- [TensorFlow with ROCm](https://github.com/ROCmSoftwarePlatform/tensorflow-upstream)
- [AMD Cloud Platform](https://www.amd.com/en/graphics/servers-solutions-rocm)
- [GPU Optimization Guide](https://www.tensorflow.org/guide/gpu)

## 🤝 Support

For AMD Cloud specific issues:
- AMD Cloud Support: support@amd-cloud.com
- ROCm GitHub: https://github.com/RadeonOpenCompute/ROCm
- Community Forum: https://community.amd.com/

For project issues:
- Check `.bob/rules.md` and `.bob/skills.md`
- Review training logs
- Contact project maintainer