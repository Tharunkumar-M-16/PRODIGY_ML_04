import os
import cv2
import numpy as np
import mediapipe as mp
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# ASL gestures
GESTURES = ['hello', 'yes', 'no', 'thanks', 'i love you', 'victory', 'not good', 'friends', 'me', 'ready']
DATA_DIR = 'asl_data'
MODEL_PATH = 'asl_model.pkl'

def collect_data():
    """Collect training data for each ASL gesture"""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    cap = cv2.VideoCapture(0)
    
    for gesture in GESTURES:
        gesture_dir = os.path.join(DATA_DIR, gesture)
        if not os.path.exists(gesture_dir):
            os.makedirs(gesture_dir)
        
        print(f"Collecting data for {gesture}. Press 'c' to capture, 'q' to quit")
        print(f"Sign description: {get_gesture_description(gesture)}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
                
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'c' to capture, 'q' to finish", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Extract and draw landmarks
            landmarks = extract_hand_landmarks(frame)
            if landmarks is not None:
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            cv2.imshow('Data Collection', frame)
            
            key = cv2.waitKey(10)
            if key == ord('c'):
                if landmarks is not None:
                    sample_count = len(os.listdir(gesture_dir))
                    np.save(os.path.join(gesture_dir, f'{sample_count}.npy'), landmarks)
                    print(f"Saved sample {sample_count} for {gesture}")
            elif key == ord('q'):
                break
                
    cap.release()
    cv2.destroyAllWindows()

def get_gesture_description(gesture):
    """Returns description of how to make each sign"""
    descriptions = {
        'hello': "Wave with open hand",
        'yes': "Thumb up (like thumbs up)",
        'no': "Thumb down and shake side-to-side",
        'thanks': "Flat hand moves from chin outward",
        'i love you': "Thumb, index and pinky extended (ILY handshape)",
        'victory': "Index and middle finger up (peace sign)",
        'not good': "Thumb down with shaking motion",
        'friends': "Interlock index fingers (hook-like motion)",
        'me': "Point to chest with index finger",
        'ready': "Cross fingers (like 'R' in ASL)"
    }
    return descriptions.get(gesture, "No description available")

def extract_hand_landmarks(image):
    """Extract hand landmarks from image using MediaPipe"""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = []
            for landmark in hand_landmarks.landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            return np.array(landmarks)
    return None

def train_model():
    """Train a Random Forest classifier on the collected data"""
    X = []
    y = []
    
    for gesture in GESTURES:
        gesture_dir = os.path.join(DATA_DIR, gesture)
        if not os.path.exists(gesture_dir):
            continue
            
        for file in os.listdir(gesture_dir):
            if file.endswith('.npy'):
                data = np.load(os.path.join(gesture_dir, file))
                X.append(data)
                y.append(gesture)
    
    if len(X) == 0:
        print("No training data found. Please collect data first.")
        return None
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model trained with accuracy: {accuracy:.2f}")
    
    # Save model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump((model, le), f)
    
    return model, le

def recognize_asl():
    """Recognize ASL gestures in real-time using trained model"""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model, le = pickle.load(f)
    except FileNotFoundError:
        print("No trained model found. Please train a model first.")
        return
    
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue
            
        frame = cv2.flip(frame, 1)
        landmarks = extract_hand_landmarks(frame)
        
        if landmarks is not None:
            # Draw landmarks
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Predict
            prediction = model.predict([landmarks])
            confidence = np.max(model.predict_proba([landmarks]))
            gesture = le.inverse_transform(prediction)[0]
            
            # Display
            cv2.putText(frame, f"Sign: {gesture}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Help: {get_gesture_description(gesture)}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        cv2.imshow('ASL Recognition', frame)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

def practice_mode():
    """Interactive mode that checks signing accuracy"""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model, le = pickle.load(f)
    except FileNotFoundError:
        print("No trained model found. Please train a model first.")
        return

    cap = cv2.VideoCapture(0)
    current_gesture = None
    correct_count = 0
    attempts = 0
    feedback = ""
    feedback_color = (0, 0, 0)
    last_prediction = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        landmarks = extract_hand_landmarks(frame)

        # Display practice UI
        if current_gesture is None:
            cv2.putText(frame, "PRACTICE MODE", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, "Press number key to practice:", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            for i, gesture in enumerate(GESTURES):
                cv2.putText(frame, f"{i+1}. {gesture}", (10, 110 + i*40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            # Show current target gesture
            cv2.putText(frame, f"PRACTICE: {current_gesture.upper()}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, get_gesture_description(current_gesture), (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 1)
            
            # Display feedback
            cv2.putText(frame, feedback, (frame.shape[1]//2 - 100, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, feedback_color, 3)
            
            # Show stats
            cv2.putText(frame, f"Correct: {correct_count}/{attempts}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'n' for next sign | 'q' to quit", (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # Process hand landmarks
        if landmarks is not None:
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Make prediction
            prediction = model.predict([landmarks])
            confidence = np.max(model.predict_proba([landmarks]))
            predicted_gesture = le.inverse_transform(prediction)[0]
            
            # Only update prediction if confidence is high
            if confidence > 0.8:
                last_prediction = predicted_gesture
            
            # Check accuracy if we have a target gesture
            if current_gesture is not None and last_prediction is not None:
                if last_prediction == current_gesture:
                    feedback = "CORRECT!"
                    feedback_color = (0, 255, 0)
                    correct_count += 1
                    attempts += 1
                    current_gesture = None  # Move to next after correct
                else:
                    feedback = f"TRY AGAIN (You signed: {last_prediction})"
                    feedback_color = (0, 0, 255)
        
        cv2.imshow('ASL Practice Mode', frame)
        
        key = cv2.waitKey(10)
        if current_gesture is None and key >= ord('1') and key <= ord('9'):
            # Select gesture to practice (1-9 keys)
            gesture_index = key - ord('1')
            if gesture_index < len(GESTURES):
                current_gesture = GESTURES[gesture_index]
                feedback = ""
                last_prediction = None
        elif key == ord('n'):
            # Next sign
            current_gesture = None
            feedback = ""
        elif key == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print(f"Practice session complete. Accuracy: {correct_count}/{attempts}")

def main():
    while True:
        print("\nEnhanced ASL Recognition System")
        print("1. Collect training data")
        print("2. Train model")
        print("3. Real-time recognition")
        print("4. Practice Mode")
        print("5. Exit")
        
        choice = input("Enter your choice: ")
        
        if choice == '1':
            collect_data()
        elif choice == '2':
            train_model()
        elif choice == '3':
            recognize_asl()
        elif choice == '4':
            practice_mode()
        elif choice == '5':
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()


    # Add to the bottom of your asl_system.py
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect', action='store_true', help='Start data collection')
    parser.add_argument('--train', action='store_true', help='Train model')
    parser.add_argument('--recognize', action='store_true', help='Start recognition')
    parser.add_argument('--practice', action='store_true', help='Start practice mode')
    args = parser.parse_args()
    
    if args.collect:
        collect_data()
    elif args.train:
        train_model()
    elif args.recognize:
        recognize_asl()
    elif args.practice:
        practice_mode()
    else:
        main()  # Show menu if no args
