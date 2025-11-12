"""
Sign Language Recognition Model using MediaPipe and TensorFlow
This module handles hand landmark extraction and model training/prediction
"""

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os


class SignLanguageRecognizer:
    def __init__(self, model_path=None):
        """
        Initialize the Sign Language Recognizer
        
        Args:
            model_path: Path to saved model (optional)
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.model = None
        self.label_map = {}
        self.reverse_label_map = {}
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def extract_landmarks(self, image):
        """
        Extract hand landmarks from an image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            landmarks: Normalized landmark coordinates (63 features: 21 points * 3 coords)
        """
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        
        landmarks = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract 21 hand landmarks (x, y, z coordinates)
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
        
        # If no hand detected, return zeros
        if len(landmarks) == 0:
            landmarks = [0.0] * 63  # 21 landmarks * 3 coordinates
        
        return np.array(landmarks)
    
    def create_model(self, num_classes):
        """
        Create a neural network model for sign language classification
        
        Args:
            num_classes: Number of sign language classes to recognize
            
        Returns:
            model: Compiled Keras model
        """
        model = keras.Sequential([
            layers.Dense(128, activation='relu', input_shape=(63,)),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, data_dir, epochs=50, batch_size=32, validation_split=0.2):
        """
        Train the model on collected data
        
        Args:
            data_dir: Directory containing training data
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data to use for validation
        """
        # Load training data
        X, y, labels = self.load_training_data(data_dir)
        
        if len(X) == 0:
            raise ValueError("No training data found. Please collect data first.")
        
        # Create label mapping
        unique_labels = sorted(list(set(labels)))
        self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
        self.reverse_label_map = {idx: label for label, idx in self.label_map.items()}
        
        # Convert labels to categorical
        y_categorical = keras.utils.to_categorical(
            [self.label_map[label] for label in labels],
            num_classes=len(unique_labels)
        )
        
        # Create and compile model
        self.model = self.create_model(len(unique_labels))
        
        # Train model
        history = self.model.fit(
            X, y_categorical,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
        return history
    
    def load_training_data(self, data_dir):
        """
        Load training data from directory
        
        Args:
            data_dir: Directory containing pickle files with training data
            
        Returns:
            X: Feature array
            y: Label array
            labels: List of label names
        """
        X = []
        y = []
        labels = []
        
        if not os.path.exists(data_dir):
            return np.array(X), np.array(y), labels
        
        for filename in os.listdir(data_dir):
            if filename.endswith('.pkl'):
                filepath = os.path.join(data_dir, filename)
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    X.extend(data['landmarks'])
                    labels.extend([data['label']] * len(data['landmarks']))
        
        return np.array(X), np.array(y), np.array(labels)
    
    def predict(self, image):
        """
        Predict sign language from an image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            prediction: Predicted class name
            confidence: Confidence score
        """
        if self.model is None:
            return None, 0.0
        
        landmarks = self.extract_landmarks(image)
        landmarks = landmarks.reshape(1, -1)
        
        predictions = self.model.predict(landmarks, verbose=0)
        predicted_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_idx]
        
        if predicted_idx in self.reverse_label_map:
            return self.reverse_label_map[predicted_idx], float(confidence)
        
        return None, 0.0
    
    def save_model(self, model_path, label_map_path):
        """
        Save the trained model and label mappings
        
        Args:
            model_path: Path to save the model
            label_map_path: Path to save label mappings
        """
        if self.model:
            self.model.save(model_path)
        
        with open(label_map_path, 'wb') as f:
            pickle.dump({
                'label_map': self.label_map,
                'reverse_label_map': self.reverse_label_map
            }, f)
    
    def load_model(self, model_path):
        """
        Load a saved model and label mappings
        
        Args:
            model_path: Path to the saved model
        """
        label_map_path = model_path.replace('.h5', '_labels.pkl')
        
        if os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
        
        if os.path.exists(label_map_path):
            with open(label_map_path, 'rb') as f:
                data = pickle.load(f)
                self.label_map = data['label_map']
                self.reverse_label_map = data['reverse_label_map']


class DataCollector:
    """Utility class for collecting training data"""
    
    def __init__(self):
        self.recognizer = SignLanguageRecognizer()
        self.collected_data = []
    
    def collect_data(self, label, num_samples=100):
        """
        Collect hand landmark data for a specific sign
        
        Args:
            label: Label for the sign (e.g., 'A', 'B', 'Hello')
            num_samples: Number of samples to collect
        """
        cap = cv2.VideoCapture(0)
        landmarks_list = []
        sample_count = 0
        
        print(f"Collecting data for '{label}'. Press SPACE to capture, ESC to finish.")
        
        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Extract landmarks
            landmarks = self.recognizer.extract_landmarks(frame)
            
            # Draw hand landmarks
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.recognizer.hands.process(image_rgb)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.recognizer.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.recognizer.mp_hands.HAND_CONNECTIONS
                    )
            
            # Display instructions
            cv2.putText(frame, f"Collecting: {label} ({sample_count}/{num_samples})", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press SPACE to capture, ESC to finish", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Spacebar to capture
                if np.sum(landmarks) != 0:  # Only save if hand is detected
                    landmarks_list.append(landmarks)
                    sample_count += 1
                    print(f"Captured sample {sample_count}/{num_samples}")
            elif key == 27:  # ESC to exit
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Save collected data
        if landmarks_list:
            os.makedirs('training_data', exist_ok=True)
            filepath = f"training_data/{label}.pkl"
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'label': label,
                    'landmarks': landmarks_list
                }, f)
            print(f"Saved {len(landmarks_list)} samples for '{label}' to {filepath}")
        
        return landmarks_list

