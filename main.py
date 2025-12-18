import cv2
import mediapipe as mp
import pyttsx3
import time
import numpy as np
from collections import deque
import threading

# ============================================================================
# ENHANCED HAND GESTURE VOICE ASSISTANT WITH NON-BLOCKING SPEECH
# ============================================================================
# Features:
# - Smooth camera rendering WITHOUT freezing during speech
# - Threaded speech system - camera continues while speaking
# - Advanced gesture detection with multiple hand poses
# - Real-time visual feedback and animations
# - Intelligent cooldown system to prevent spam
# - Enhanced UI with status indicators
# ============================================================================

# Initialize MediaPipe Hands with optimized settings
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    model_complexity=0  # Faster processing
)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ============================================================================
# CONFIGURATION SETTINGS
# ============================================================================

# Camera settings for smooth performance
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_BUFFER_SIZE = 1

# Gesture detection settings
GESTURE_STABILITY_FRAMES = 10  # Frames needed for stable detection
GESTURE_COOLDOWN = 2.5  # Seconds between same gesture

# Visual settings
UI_COLOR_PRIMARY = (0, 255, 0)  # Green
UI_COLOR_SECONDARY = (255, 255, 255)  # White
UI_COLOR_BACKGROUND = (0, 0, 0)  # Black
UI_COLOR_WARNING = (0, 165, 255)  # Orange
UI_COLOR_SPEAKING = (255, 0, 255)  # Magenta for speaking indicator
UI_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Frame smoothing settings
FRAME_SMOOTHING_ENABLED = True
SMOOTHING_BUFFER_SIZE = 3

# ============================================================================
# GLOBAL STATE MANAGEMENT
# ============================================================================

class GestureState:
    """Manages gesture detection state"""
    def __init__(self):
        self.timers = {}
        self.current_gesture = None
        self.stable_count = 0
        self.has_spoken = False
        self.last_detection_time = time.time()
        self.cooldown_display = 0
        self.is_speaking = False  # Track if currently speaking
        self.speaking_message = ""  # Message being spoken
        
    def reset(self):
        """Reset current gesture state"""
        self.current_gesture = None
        self.stable_count = 0
        self.has_spoken = False
        
    def can_speak(self, gesture_name):
        """Check if gesture can trigger speech"""
        current_time = time.time()
        
        if gesture_name not in self.timers:
            self.timers[gesture_name] = 0
        
        time_since_last = current_time - self.timers[gesture_name]
        
        if time_since_last >= GESTURE_COOLDOWN:
            self.timers[gesture_name] = current_time
            return True
        else:
            self.cooldown_display = GESTURE_COOLDOWN - time_since_last
            return False
    
    def update_stability(self, detected_gesture):
        """Update gesture stability counter"""
        if detected_gesture == self.current_gesture:
            self.stable_count += 1
        else:
            self.current_gesture = detected_gesture
            self.stable_count = 0
            self.has_spoken = False
        
        return self.stable_count >= GESTURE_STABILITY_FRAMES

class FrameSmoother:
    """Smooths frames to reduce jitter"""
    def __init__(self, buffer_size=SMOOTHING_BUFFER_SIZE):
        self.buffer = deque(maxlen=buffer_size)
        
    def add_frame(self, frame):
        """Add frame to buffer"""
        self.buffer.append(frame.copy())
        
    def get_smoothed_frame(self):
        """Get averaged frame"""
        if len(self.buffer) == 0:
            return None
        
        if not FRAME_SMOOTHING_ENABLED or len(self.buffer) == 1:
            return self.buffer[-1]
        
        # Average frames for smoothing
        smoothed = np.mean(self.buffer, axis=0).astype(np.uint8)
        return smoothed

# ============================================================================
# THREADED SPEECH ENGINE - CAMERA NEVER FREEZES!
# ============================================================================

class SpeechThread(threading.Thread):
    """
    Runs speech in separate thread so camera continues smoothly
    This is the KEY to preventing camera lag during speech!
    """
    def __init__(self, text, gesture_state):
        threading.Thread.__init__(self)
        self.text = text
        self.gesture_state = gesture_state
        self.daemon = True  # Thread dies when main program exits
        
    def run(self):
        """Execute speech in background thread"""
        try:
            self.gesture_state.is_speaking = True
            self.gesture_state.speaking_message = self.text
            
            # Create fresh engine for this thread
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 1.0)
            
            # Set female voice if available
            voices = engine.getProperty('voices')
            for voice in voices:
                if "zira" in voice.name.lower() or "female" in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
            
            print(f"🔊 Speaking: {self.text}")
            engine.say(self.text)
            engine.runAndWait()
            engine.stop()
            del engine
            
            self.gesture_state.is_speaking = False
            self.gesture_state.speaking_message = ""
            
        except Exception as e:
            print(f"❌ Speech error: {e}")
            self.gesture_state.is_speaking = False
            self.gesture_state.speaking_message = ""

def speak_async(text, gesture_state):
    """
    Start speech in background thread - camera keeps running!
    Non-blocking speech = smooth camera experience
    """
    speech_thread = SpeechThread(text, gesture_state)
    speech_thread.start()

# ============================================================================
# GESTURE DETECTION SYSTEM
# ============================================================================

def detect_gesture(landmarks):
    """
    Advanced gesture detection from hand landmarks
    Returns: (gesture_name, message, confidence)
    """
    # Extract key landmark points
    thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    index_tip = landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_tip = landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_pip = landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    ring_tip = landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_pip = landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    pinky_tip = landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    pinky_pip = landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
    wrist = landmarks.landmark[mp_hands.HandLandmark.WRIST]
    
    # Calculate which fingers are extended
    index_up = index_tip.y < index_pip.y
    middle_up = middle_tip.y < middle_pip.y
    ring_up = ring_tip.y < ring_pip.y
    pinky_up = pinky_tip.y < pinky_pip.y
    thumb_up = thumb_tip.y < thumb_ip.y
    
    fingers_up = sum([index_up, middle_up, ring_up, pinky_up])
    
    # Gesture recognition logic
    
    # Thumbs Up - thumb extended upward, fingers closed
    if thumb_tip.y < index_pip.y - 0.1 and fingers_up == 0:
        return "thumbs_up", "Yes, I agree.", 0.95
    
    # Open Palm - all fingers extended
    if fingers_up == 4 and thumb_up:
        return "open_palm", "Hello! How are you?", 0.95
    
    # Peace Sign - index and middle fingers up
    if index_up and middle_up and not ring_up and not pinky_up:
        return "peace", "Thank you so much!", 0.90
    
    # Love Sign - index and pinky up
    if index_up and pinky_up and not middle_up and not ring_up:
        return "love", "I love you!", 0.90
    
    # Fist - all fingers closed
    if fingers_up == 0 and not (thumb_tip.y < index_pip.y - 0.1):
        return "fist", "No, please stop.", 0.90
    
    # Pointing - only index finger up
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "pointing", "Look over there!", 0.85
    
    return None, None, 0.0

# ============================================================================
# UI RENDERING SYSTEM
# ============================================================================

def draw_header(frame, gesture_state):
    """Draw header with app title and status"""
    header_height = 70
    cv2.rectangle(frame, (0, 0), (frame.shape[1], header_height), 
                  UI_COLOR_BACKGROUND, -1)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], header_height), 
                  UI_COLOR_PRIMARY, 2)
    
    cv2.putText(frame, "HAND GESTURE VOICE ASSISTANT", (20, 30),
                UI_FONT, 0.8, UI_COLOR_PRIMARY, 2)
    
    # Status indicator with speaking state
    if gesture_state.is_speaking:
        status = "🔊 SPEAKING"
        status_color = UI_COLOR_SPEAKING
    elif gesture_state.current_gesture is None:
        status = "READY"
        status_color = UI_COLOR_PRIMARY
    else:
        status = "DETECTING"
        status_color = UI_COLOR_WARNING
    
    cv2.putText(frame, f"Status: {status}", (20, 55),
                UI_FONT, 0.5, status_color, 1)

def draw_gesture_info(frame, gesture_name, message, gesture_state):
    """Draw detected gesture information"""
    if message:
        info_y = 90
        box_height = 80
        
        # Draw info box
        cv2.rectangle(frame, (10, info_y), (frame.shape[1] - 10, info_y + box_height),
                     UI_COLOR_BACKGROUND, -1)
        cv2.rectangle(frame, (10, info_y), (frame.shape[1] - 10, info_y + box_height),
                     UI_COLOR_PRIMARY, 2)
        
        # Gesture name
        cv2.putText(frame, f"Gesture: {gesture_name.replace('_', ' ').title()}", 
                   (20, info_y + 30), UI_FONT, 0.7, UI_COLOR_PRIMARY, 2)
        
        # Message
        cv2.putText(frame, f"Message: {message}", 
                   (20, info_y + 60), UI_FONT, 0.6, UI_COLOR_SECONDARY, 1)
    
    # Show speaking indicator if currently speaking
    if gesture_state.is_speaking:
        speaking_y = 180
        cv2.rectangle(frame, (10, speaking_y), (frame.shape[1] - 10, speaking_y + 50),
                     (50, 0, 50), -1)
        cv2.rectangle(frame, (10, speaking_y), (frame.shape[1] - 10, speaking_y + 50),
                     UI_COLOR_SPEAKING, 2)
        cv2.putText(frame, f"🔊 Speaking: {gesture_state.speaking_message}", 
                   (20, speaking_y + 30), UI_FONT, 0.6, UI_COLOR_SPEAKING, 2)

def draw_footer(frame):
    """Draw footer with instructions"""
    footer_y = frame.shape[0] - 60
    cv2.rectangle(frame, (0, footer_y), (frame.shape[1], frame.shape[0]),
                 UI_COLOR_BACKGROUND, -1)
    cv2.rectangle(frame, (0, footer_y), (frame.shape[1], frame.shape[0]),
                 UI_COLOR_PRIMARY, 1)
    
    instructions = [
        "Press ESC to exit  |  Show hand gestures to activate voice",
    ]
    
    y_offset = footer_y + 25
    for instruction in instructions:
        cv2.putText(frame, instruction, (20, y_offset),
                   UI_FONT, 0.5, UI_COLOR_SECONDARY, 1)
        y_offset += 25

def draw_fps(frame, fps):
    """Draw FPS counter"""
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 120, 30),
                UI_FONT, 0.6, UI_COLOR_PRIMARY, 2)

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application loop"""
    
    # Initialize camera with optimization
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, CAMERA_BUFFER_SIZE)
    
    # Initialize state managers
    gesture_state = GestureState()
    frame_smoother = FrameSmoother()
    
    # FPS calculation
    fps_time = time.time()
    fps_counter = 0
    fps_display = 0
    
    print("\n" + "="*60)
    print("🤖 ENHANCED HAND GESTURE VOICE ASSISTANT")
    print("="*60)
    print("\n📋 Available Gestures:")
    print("  🖐️  Open Palm      → Hello! How are you?")
    print("  👍 Thumbs Up      → Yes, I agree.")
    print("  ✊ Fist           → No, please stop.")
    print("  ✌️  Peace Sign     → Thank you so much!")
    print("  🤟 Love Sign      → I love you!")
    print("  👉 Pointing       → Look over there!")
    print("\n⚡ Features:")
    print("  • Smooth camera rendering (NO LAG during speech!)")
    print("  • Non-blocking threaded speech system")
    print("  • Real-time gesture detection")
    print("  • Intelligent cooldown system")
    print("  • Visual feedback")
    print("\n⌨️  Press ESC to exit")
    print("="*60 + "\n")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Failed to grab frame")
            continue
        
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Add to smoother
        frame_smoother.add_frame(frame)
        smoothed_frame = frame_smoother.get_smoothed_frame()
        
        if smoothed_frame is None:
            continue
        
        # Process frame with MediaPipe
        rgb = cv2.cvtColor(smoothed_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True
        
        detected_gesture = None
        detected_message = None
        
        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    smoothed_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                
                gesture_name, message, confidence = detect_gesture(hand_landmarks)
                if gesture_name:
                    detected_gesture = gesture_name
                    detected_message = message
        
        # Update gesture stability
        is_stable = gesture_state.update_stability(detected_gesture)
        
        # Trigger speech on stable gesture (NON-BLOCKING!)
        if is_stable and detected_gesture and not gesture_state.has_spoken:
            if gesture_state.can_speak(detected_gesture):
                # THIS IS THE KEY: speak_async instead of speak
                # Camera keeps running smoothly while speaking!
                speak_async(detected_message, gesture_state)
                gesture_state.has_spoken = True
        
        # Calculate FPS
        fps_counter += 1
        if time.time() - fps_time > 1.0:
            fps_display = fps_counter
            fps_counter = 0
            fps_time = time.time()
        
        # Draw UI elements
        draw_header(smoothed_frame, gesture_state)
        draw_gesture_info(smoothed_frame, detected_gesture or "None", 
                         detected_message, gesture_state)
        draw_footer(smoothed_frame)
        draw_fps(smoothed_frame, fps_display)
        
        # Display frame (NEVER BLOCKS - camera always smooth!)
        cv2.imshow('Gesture Assistant', smoothed_frame)
        
        # Exit on ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("\n✅ Application closed successfully!")

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()