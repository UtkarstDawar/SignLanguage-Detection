import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
from datetime import datetime

# ==============================
# UI THEME SETTINGS
# ==============================
ctk.set_appearance_mode("Dark") 
ctk.set_default_color_theme("dark-blue")

class GestureRecognitionSystem(ctk.CTk):
    def __init__(self):
        super().__init__()

        # --- SYSTEM CONFIGURATION ---
        self.title("SmartHands AI | Real-time Translator")
        self.geometry("1250x850")
        
        # Define the vocabulary (Must match training data)
        self.labels = np.array(['hello', 'thanks', 'iloveyou', 'yes', 'no', 'help', 'please'])
        
        # Access Control limits
        self.ACCESS_START = 18 # 6 PM
        self.ACCESS_END = 22   # 10 PM
        
        # Set this to True to test outside of 6-10 PM
        self.DEV_OVERRIDE = False 

        # --- INITIALIZATION ---
        self.initialize_models()
        self.streaming_active = False
        self.show_landmarks = True 
        
        # Grid Layout Setup
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        self.build_control_panel()
        self.build_display_area()

    def initialize_models(self):
        """Loads the trained LSTM model and MediaPipe solutions."""
        try:
            self.model = load_model('action.h5')
            self.model_ready = True
            print("AI Model loaded successfully.")
        except Exception as e:
            self.model_ready = False
            messagebox.showerror("Critical Error", f"Could not load AI Model.\nDetails: {e}")

        # MediaPipe Setup
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5
        )
        
        # Buffer to hold 30 frames for LSTM
        self.input_sequence = []
        self.min_confidence = 0.80

    def build_control_panel(self):
        """Creates the sidebar with buttons and info."""
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(5, weight=1)

        # Title
        ctk.CTkLabel(self.sidebar, text="GESTURE AI", font=ctk.CTkFont(size=22, weight="bold")).grid(row=0, column=0, padx=20, pady=(30, 10))
        
        # System Status Indicator
        self.status_btn = ctk.CTkButton(self.sidebar, text="SYSTEM OFF", fg_color="#95a5a6", hover=False, height=35)
        self.status_btn.grid(row=1, column=0, padx=20, pady=15)

        # Main Toggle Button
        self.camera_btn = ctk.CTkButton(self.sidebar, text="ACTIVATE CAMERA", command=self.handle_camera_toggle, fg_color="#2ecc71")
        self.camera_btn.grid(row=2, column=0, padx=20, pady=10)

        # Skeleton Toggle
        self.skeleton_switch = ctk.CTkSwitch(self.sidebar, text="Overlay Skeleton", command=self.toggle_overlay)
        self.skeleton_switch.select()
        self.skeleton_switch.grid(row=3, column=0, padx=20, pady=20)

        # Instructions
        info_text = "Instructions:\n\n1. Ensure good lighting.\n2. Perform sign clearly.\n3. Hold for 1 second."
        ctk.CTkLabel(self.sidebar, text=info_text, justify="left", text_color="gray").grid(row=4, column=0, padx=20, pady=20)

        # Footer Time Info
        self.time_display = ctk.CTkLabel(self.sidebar, text="Access Hours:\n18:00 - 22:00", font=("Arial", 10))
        self.time_display.grid(row=6, column=0, padx=20, pady=20)

    def build_display_area(self):
        """Creates the main video feed and prediction output area."""
        self.main_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.main_panel.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)

        # Camera Feed Container
        self.cam_frame = ctk.CTkFrame(self.main_panel, width=800, height=550, corner_radius=15)
        self.cam_frame.pack(pady=10, fill="both", expand=True)
        
        self.cam_label = tk.Label(self.cam_frame, bg="#1a1a1a", text="Waiting for Input...", fg="white", font=("Arial", 16))
        self.cam_label.place(relx=0.5, rely=0.5, anchor="center")

        # Results Dashboard
        self.dashboard = ctk.CTkFrame(self.main_panel, height=120)
        self.dashboard.pack(fill="x", pady=15)

        # Result Labels
        ctk.CTkLabel(self.dashboard, text="PREDICTION:", font=("Arial", 14, "bold")).pack(side="left", padx=(30, 10))
        self.result_text = ctk.CTkLabel(self.dashboard, text="---", font=("Arial", 36, "bold"), text_color="#3498db")
        self.result_text.pack(side="left", padx=10)

        # Confidence Meter
        ctk.CTkLabel(self.dashboard, text="Accuracy:").pack(side="right", padx=10)
        self.progress_bar = ctk.CTkProgressBar(self.dashboard, width=250, height=15)
        self.progress_bar.set(0)
        self.progress_bar.pack(side="right", padx=30)

    def toggle_overlay(self):
        self.show_landmarks = self.skeleton_switch.get()

    def verify_time_access(self):
        """Checks if current time is within allowed operational window."""
        if self.DEV_OVERRIDE: 
            return True
        
        current_h = datetime.now().hour
        if self.ACCESS_START <= current_h < self.ACCESS_END:
            self.status_btn.configure(text="ACCESS GRANTED", fg_color="#27ae60") # Green
            return True
        else:
            self.status_btn.configure(text="ACCESS DENIED", fg_color="#c0392b") # Red
            return False

    def handle_camera_toggle(self):
        if not self.verify_time_access():
            messagebox.showwarning("Access Restricted", "System is strictly operational between 6:00 PM and 10:00 PM.")
            return

        if self.streaming_active:
            # Turn Off
            self.streaming_active = False
            self.camera_btn.configure(text="ACTIVATE CAMERA", fg_color="#2ecc71")
            self.cam_label.configure(image='', text="Camera Offline", bg="#1a1a1a")
            self.result_text.configure(text="---")
            self.progress_bar.set(0)
            if hasattr(self, 'video_cap'): 
                self.video_cap.release()
        else:
            # Turn On
            self.streaming_active = True
            self.camera_btn.configure(text="STOP CAMERA", fg_color="#e74c3c")
            self.video_cap = cv2.VideoCapture(0)
            self.video_loop()

    def process_frame(self, image):
        """Helper to process image with MediaPipe."""
        image.flags.writeable = False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image, results

    def get_coordinates(self, results):
        """Extracts and flattens hand coordinates."""
        lh = np.zeros(21*3)
        rh = np.zeros(21*3)
        
        if results.left_hand_landmarks:
            lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
            
        if results.right_hand_landmarks:
            rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
            
        return np.concatenate([lh, rh])

    def video_loop(self):
        if self.streaming_active:
            ret, frame = self.video_cap.read()
            if ret:
                # 1. AI Processing
                image, results = self.process_frame(frame)
                
                # 2. Draw Skeleton (if enabled)
                if self.show_landmarks:
                    self.mp_drawing.draw_landmarks(image, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)
                    self.mp_drawing.draw_landmarks(image, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)

                # 3. Prediction Logic
                keypoints = self.get_coordinates(results)
                self.input_sequence.append(keypoints)
                
                # Maintain buffer size of 30
                self.input_sequence = self.input_sequence[-30:]

                # Only predict if we have enough data
                if len(self.input_sequence) == 30:
                    prediction = self.model.predict(np.expand_dims(self.input_sequence, axis=0), verbose=0)[0]
                    best_match_idx = np.argmax(prediction)
                    confidence = prediction[best_match_idx]

                    if confidence > self.min_confidence:
                        detected_word = self.labels[best_match_idx]
                        self.result_text.configure(text=detected_word.upper())
                        self.progress_bar.set(confidence)
                        
                        # Visual indicator change based on confidence
                        if confidence > 0.95:
                            self.progress_bar.configure(progress_color="#00cec9") # Cyan for high conf
                        else:
                            self.progress_bar.configure(progress_color="#f1c40f") # Yellow for med conf
                    else:
                        self.progress_bar.set(0)

                # 4. Update UI Image
                # Smart Resize to fit the window
                frame_h, frame_w, _ = image.shape
                aspect_ratio = frame_w / frame_h
                
                target_w = self.cam_frame.winfo_width()
                # Safety check to prevent crash on startup
                if target_w > 1: 
                    target_h = int(target_w / aspect_ratio)
                    image = cv2.resize(image, (target_w, target_h))

                # Convert to Tkinter compatible format
                final_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                imgtk = ImageTk.PhotoImage(image=final_img)
                self.cam_label.imgtk = imgtk
                self.cam_label.configure(image=imgtk)

            # Loop call (runs every 10ms)
            self.after(10, self.video_loop)

if __name__ == "__main__":
    app = GestureRecognitionSystem()
    app.mainloop()