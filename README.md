# Sign Language Recognition System

A deep learning-based sign language recognition system that uses MediaPipe for hand detection and TensorFlow/Keras for gesture classification. The system includes a user-friendly web interface built with Streamlit for real-time sign language recognition.

## Features

- 🤟 Real-time sign language recognition using webcam
- 🎯 Hand landmark detection using MediaPipe
- 🧠 Deep learning model using TensorFlow/Keras
- 🌐 Web-based interface using Streamlit
- 📊 Training utilities for custom sign recognition
- 💾 Model saving and loading capabilities

## Requirements

- Python 3.8 or higher
- Webcam
- See `requirements.txt` for Python dependencies

## Installation

1. Clone or download this repository

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Collect Training Data

First, you need to collect training data for the signs you want to recognize:

```bash
python collect_data.py --label A --samples 100
python collect_data.py --label B --samples 100
python collect_data.py --label Hello --samples 100
```

This will:
- Open your webcam
- Allow you to show the sign for the specified label
- Press SPACE to capture samples
- Press ESC to finish
- Save the data to `training_data/` directory

### 2. Train the Model

After collecting data for multiple signs, train the model:

```bash
python train_model.py --epochs 50 --batch_size 32
```

Options:
- `--data_dir`: Directory containing training data (default: `training_data`)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size for training (default: 32)
- `--validation_split`: Validation split ratio (default: 0.2)
- `--model_dir`: Directory to save the model (default: `model`)

The trained model will be saved to `model/sign_language_model.h5`

### 3. Run the Web Interface

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

The interface will open in your browser. You can:
- Load the trained model
- Start the camera for real-time recognition
- See predictions with confidence scores
- View prediction history

## Project Structure

```
.
├── app.py                  # Streamlit web interface
├── sign_language_model.py # Core model and recognition logic
├── train_model.py         # Training script
├── collect_data.py        # Data collection script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── training_data/        # Training data (created after data collection)
└── model/                # Saved models (created after training)
```

## How It Works

1. **Hand Detection**: Uses MediaPipe Hands to detect and extract 21 hand landmarks (x, y, z coordinates) from each frame
2. **Feature Extraction**: Converts hand landmarks into a 63-dimensional feature vector (21 points × 3 coordinates)
3. **Classification**: Uses a neural network with multiple dense layers to classify the sign
4. **Real-time Recognition**: Processes webcam frames and displays predictions in real-time

## Model Architecture

The neural network consists of:
- Input layer: 63 features (hand landmarks)
- Dense layer 1: 128 neurons with ReLU activation
- Dropout: 0.3
- Dense layer 2: 64 neurons with ReLU activation
- Dropout: 0.3
- Dense layer 3: 32 neurons with ReLU activation
- Output layer: N neurons (one per sign class) with softmax activation

## Tips for Better Recognition

1. **Good Lighting**: Ensure adequate lighting for better hand detection
2. **Consistent Background**: Use a plain background for better results
3. **Clear Gestures**: Make sure your hand is fully visible in the frame
4. **Multiple Samples**: Collect at least 100 samples per sign for better accuracy
5. **Variation**: Include slight variations in hand position and angle in training data

## Customization

You can customize the model architecture in `sign_language_model.py` by modifying the `create_model()` method. You can also adjust:
- Number of layers
- Neurons per layer
- Dropout rates
- Activation functions
- Optimizer and learning rate

## Troubleshooting

- **Camera not working**: Make sure no other application is using the camera
- **Model not found**: Train a model first using `train_model.py`
- **Low accuracy**: Collect more training data with better variation
- **Hand not detected**: Ensure good lighting and hand is fully visible

## License

This project is open source and available for educational purposes.

## Future Improvements

- Support for two-handed signs
- Temporal modeling (sequence of frames)
- More sign language alphabets and words
- Mobile app version
- Integration with speech synthesis

