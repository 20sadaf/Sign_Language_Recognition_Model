"""
Streamlit Web Interface for Sign Language Recognition
"""

import streamlit as st
import cv2
import numpy as np
from sign_language_model import SignLanguageRecognizer
import time

# Page configuration
st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

# Initialize session state
if 'recognizer' not in st.session_state:
    st.session_state.recognizer = None
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

def load_model():
    """Load the trained model"""
    try:
        recognizer = SignLanguageRecognizer('model/sign_language_model.h5')
        if recognizer.model is not None:
            return recognizer
        else:
            return None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def main():
    st.title("🤟 Sign Language Recognition System")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model loading
        if st.button("Load Model", type="primary"):
            with st.spinner("Loading model..."):
                st.session_state.recognizer = load_model()
                if st.session_state.recognizer:
                    st.success("Model loaded successfully!")
                else:
                    st.error("Model not found. Please train a model first.")
        
        st.markdown("---")
        
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05
        )
        
        st.markdown("---")
        
        # Instructions
        st.header("📖 Instructions")
        st.markdown("""
        1. Click **Load Model** to load a trained model
        2. Click **Start Camera** to begin recognition
        3. Show sign language gestures to the camera
        4. The system will recognize and display the sign
        """)
        
        st.markdown("---")
        
        # Model info
        if st.session_state.recognizer and st.session_state.recognizer.model:
            st.header("📊 Model Info")
            st.write(f"Model loaded: ✅")
            if st.session_state.recognizer.reverse_label_map:
                num_classes = len(st.session_state.recognizer.reverse_label_map)
                st.write(f"Classes: {num_classes}")
                st.write("Recognized signs:")
                for idx, label in sorted(st.session_state.recognizer.reverse_label_map.items()):
                    st.write(f"  - {label}")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📹 Camera Feed")
        
        # Camera controls
        col_start, col_stop = st.columns(2)
        with col_start:
            if st.button("🎥 Start Camera", disabled=st.session_state.camera_active):
                if st.session_state.recognizer and st.session_state.recognizer.model:
                    st.session_state.camera_active = True
                    st.rerun()
                else:
                    st.error("Please load a model first!")
        
        with col_stop:
            if st.button("⏹️ Stop Camera", disabled=not st.session_state.camera_active):
                st.session_state.camera_active = False
                st.rerun()
        
        # Camera feed
        if st.session_state.camera_active:
            camera_placeholder = st.empty()
            prediction_placeholder = st.empty()
            
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("Could not open camera. Please check your camera connection.")
                st.session_state.camera_active = False
            else:
                frame_count = 0
                last_prediction_time = time.time()
                prediction_interval = 0.5  # Predict every 0.5 seconds
                
                while st.session_state.camera_active:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Flip frame horizontally for mirror effect
                    frame = cv2.flip(frame, 1)
                    
                    # Make prediction at intervals
                    current_time = time.time()
                    if current_time - last_prediction_time >= prediction_interval:
                        prediction, confidence = st.session_state.recognizer.predict(frame)
                        last_prediction_time = current_time
                        
                        if prediction and confidence >= confidence_threshold:
                            st.session_state.predictions_history.append({
                                'prediction': prediction,
                                'confidence': confidence,
                                'time': current_time
                            })
                            # Keep only last 10 predictions
                            if len(st.session_state.predictions_history) > 10:
                                st.session_state.predictions_history.pop(0)
                    
                    # Draw hand landmarks
                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = st.session_state.recognizer.hands.process(image_rgb)
                    
                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            st.session_state.recognizer.mp_drawing.draw_landmarks(
                                frame, hand_landmarks, 
                                st.session_state.recognizer.mp_hands.HAND_CONNECTIONS
                            )
                    
                    # Display current prediction
                    if st.session_state.predictions_history:
                        latest = st.session_state.predictions_history[-1]
                        if latest['confidence'] >= confidence_threshold:
                            cv2.putText(frame, 
                                      f"Sign: {latest['prediction']} ({latest['confidence']:.2f})",
                                      (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Convert BGR to RGB for display
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    camera_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                    
                    frame_count += 1
                    time.sleep(0.03)  # Small delay to control frame rate
                
                cap.release()
        else:
            st.info("Click 'Start Camera' to begin recognition")
    
    with col2:
        st.header("📝 Predictions")
        
        if st.session_state.predictions_history:
            # Display latest prediction prominently
            latest = st.session_state.predictions_history[-1]
            if latest['confidence'] >= confidence_threshold:
                st.success(f"**{latest['prediction']}**")
                st.progress(latest['confidence'])
                st.caption(f"Confidence: {latest['confidence']:.2%}")
            
            st.markdown("---")
            st.subheader("Recent Predictions")
            
            # Display recent predictions
            for pred in reversed(st.session_state.predictions_history[-5:]):
                if pred['confidence'] >= confidence_threshold:
                    col_pred, col_conf = st.columns([2, 1])
                    with col_pred:
                        st.write(pred['prediction'])
                    with col_conf:
                        st.write(f"{pred['confidence']:.2%}")
        else:
            st.info("No predictions yet. Start the camera to see predictions here.")
        
        # Clear history button
        if st.button("Clear History"):
            st.session_state.predictions_history = []
            st.rerun()

if __name__ == "__main__":
    main()

