"""
Training script for Sign Language Recognition Model
"""

import os
from sign_language_model import SignLanguageRecognizer
import argparse

def main():
    parser = argparse.ArgumentParser(description='Train Sign Language Recognition Model')
    parser.add_argument('--data_dir', type=str, default='training_data',
                       help='Directory containing training data')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--validation_split', type=float, default=0.2,
                       help='Validation split ratio')
    parser.add_argument('--model_dir', type=str, default='model',
                       help='Directory to save the trained model')
    
    args = parser.parse_args()
    
    # Create model directory
    os.makedirs(args.model_dir, exist_ok=True)
    
    # Initialize recognizer
    recognizer = SignLanguageRecognizer()
    
    print("Starting training...")
    print(f"Data directory: {args.data_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    
    # Train model
    try:
        history = recognizer.train_model(
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_split=args.validation_split
        )
        
        # Save model
        model_path = os.path.join(args.model_dir, 'sign_language_model.h5')
        label_map_path = os.path.join(args.model_dir, 'sign_language_model_labels.pkl')
        recognizer.save_model(model_path, label_map_path)
        
        print(f"\nModel saved to {model_path}")
        print(f"Label mappings saved to {label_map_path}")
        
        # Print training summary
        final_accuracy = history.history['accuracy'][-1]
        final_val_accuracy = history.history['val_accuracy'][-1]
        print(f"\nTraining completed!")
        print(f"Final training accuracy: {final_accuracy:.4f}")
        print(f"Final validation accuracy: {final_val_accuracy:.4f}")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())

