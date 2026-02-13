import os
import cv2
import numpy as np
import mediapipe as mp
import time

# --- PROJECT CONFIGURATION ---
# Path where data will be saved
DATASET_DIR = os.path.join('SignLanguage_Dataset') 

# List of signs to record
TARGET_SIGNS = np.array(['hello', 'thanks', 'iloveyou'])

# Recording parameters
NUM_SEQUENCES = 30       # Number of videos per sign
FRAMES_PER_SEQUENCE = 30 # Frames inside each video

# MediaPipe shortcut setup
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Create folders for each sign if they don't exist
for sign in TARGET_SIGNS:
    for seq in range(NUM_SEQUENCES):
        try:
            os.makedirs(os.path.join(DATASET_DIR, sign, str(seq)), exist_ok=True)
        except OSError as e:
            print(f"Error creating directory: {e}")

def detect_landmarks(frame, model):
    """
    Process the image and return landmarks.
    """
    # Convert BGR to RGB for MediaPipe
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_rgb.flags.writeable = False
    
    # Prediction make karein
    results = model.process(img_rgb)
    
    # Back to BGR for rendering
    img_rgb.flags.writeable = True
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return img_bgr, results

def process_keypoints(results):
    """
    Extracts and normalizes keypoints relative to the wrist.
    This makes the model independent of hand position on screen.
    """
    
    # Left Hand Processing
    if results.left_hand_landmarks:
        # Get all x,y,z points
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark])
        # Wrist is the first point (index 0)
        wrist = lh[0]
        # Normalize: Subtract wrist coordinates from all points
        lh = (lh - wrist).flatten()
    else:
        # Fill with zeros if hand not visible
        lh = np.zeros(21*3)
        
    # Right Hand Processing
    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark])
        wrist = rh[0]
        rh = (rh - wrist).flatten()
    else:
        rh = np.zeros(21*3)
        
    return np.concatenate([lh, rh])

# --- MAIN EXECUTION ---

cap = cv2.VideoCapture(0)

# Check if camera opened
if not cap.isOpened():
    print("Error: Camera not accessible!")
    exit()

# Set up the holistic model
with mp_holistic.Holistic(min_detection_confidence=0.7, min_tracking_confidence=0.7) as holistic:
    
    # Loop through each sign (Hello -> Thanks -> ...)
    for sign in TARGET_SIGNS:
        
        # Loop through videos (0 to 29)
        for seq_idx in range(NUM_SEQUENCES):
            
            # Loop through frames (0 to 29)
            for frame_idx in range(FRAMES_PER_SEQUENCE):

                ret, frame = cap.read()
                if not ret:
                    print("Frame read error")
                    break
                
                # Make detections
                image, results = detect_landmarks(frame, holistic)

                # Draw landmarks on screen (Visual feedback)
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

                # UI Logic: Wait logic for the first frame
                if frame_idx == 0:
                    cv2.putText(image, 'GET READY!', (120, 200), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                    cv2.putText(image, f'Collection for: {sign.upper()} - Video #{seq_idx}', (15, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
                    
                    cv2.imshow('Data Collector', image)
                    cv2.waitKey(2000) # Wait 2 seconds between videos
                else: 
                    # Regular recording UI
                    cv2.putText(image, f'Recording {sign} | Video {seq_idx} | Frame {frame_idx}', (15, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1, cv2.LINE_AA)

                # Save Data
                keypoints = process_keypoints(results)
                save_path = os.path.join(DATASET_DIR, sign, str(seq_idx), str(frame_idx))
                np.save(save_path, keypoints)

                # Show to user
                cv2.imshow('Data Collector', image)

                # Quit button
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

    cap.release()
    cv2.destroyAllWindows()