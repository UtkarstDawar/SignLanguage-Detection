import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard

# ==============================
# PROJECT SETTINGS
# ==============================
DATASET_ROOT = os.path.join('MP_Data') 

# Define the gestures we want to train
# NOTE: This list must be identical to the one in your data collection script
GESTURES = np.array(['hello', 'thanks', 'iloveyou', 'yes', 'no', 'help', 'please'])

# Data constants
NUM_VIDEOS = 30       # Videos per gesture
FRAMES_PER_VIDEO = 30 # Frames per video

# Create a dictionary to map words to numbers (e.g., 'hello' -> 0)
label_map = {label: num for num, label in enumerate(GESTURES)}

# ==============================
# STEP 1: PREPARE DATA
# ==============================
def load_dataset():
    input_data = []
    target_labels = []

    print(f"Loading data from {DATASET_ROOT}...")

    for gesture in GESTURES:
        print(f"--> Processing gesture: {gesture}")
        
        for sequence_idx in range(NUM_VIDEOS):
            window = []
            try:
                # Load all 30 frames for a single video sequence
                for frame_idx in range(FRAMES_PER_VIDEO):
                    # Construct file path
                    file_path = os.path.join(DATASET_ROOT, gesture, str(sequence_idx), f"{frame_idx}.npy")
                    
                    # Load the keypoints
                    res = np.load(file_path)
                    window.append(res)
                
                input_data.append(window)
                target_labels.append(label_map[gesture])
                
            except FileNotFoundError:
                print(f"    [Warning] Missing frame in sequence {sequence_idx} for {gesture}")
            except Exception as e:
                print(f"    [Error] {e}")

    return np.array(input_data), np.array(target_labels)

# Load everything
features, targets = load_dataset()

# Convert labels to binary class matrix (One-Hot Encoding)
targets_encoded = to_categorical(targets).astype(int)

# Split data: 95% for training, 5% for testing
X_train, X_test, y_train, y_test = train_test_split(features, targets_encoded, test_size=0.05)

print(f"\nData Split Complete: {len(X_train)} Training samples, {len(X_test)} Test samples.")

# ==============================
# STEP 2: BUILD NEURAL NETWORK
# ==============================
print("\nBuilding LSTM Model...")

model = Sequential()

# Layer 1: LSTM (Long Short-Term Memory) to detect patterns over time
# We use 64 units and return sequences so the next layer can see the timing
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 126)))

# Layer 2: Deeper LSTM layer for complex features
model.add(LSTM(128, return_sequences=True, activation='relu'))

# Layer 3: Final LSTM layer
model.add(LSTM(64, return_sequences=False, activation='relu'))

# Layer 4: Dense layers for decision making
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

# Output Layer: Softmax gives the probability for each gesture
model.add(Dense(GESTURES.shape[0], activation='softmax'))

# Compile with Adam optimizer (standard for this type of problem)
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# ==============================
# STEP 3: TRAIN MODEL
# ==============================
print("\nStarting Training on M2 Neural Engine...")

# We use TensorBoard for logging (optional, but good for analysis)
log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

# Train for 200 epochs (iterations)
model.fit(X_train, y_train, epochs=200, callbacks=[tb_callback])

# ==============================
# STEP 4: EXPORT
# ==============================
model.save('action.h5')
print("\n--------------------------------------------------")
print("TRAINING COMPLETE: Model saved as 'action.h5'")
print("--------------------------------------------------")