"""
AI Virtual Mouse - Main Execution Script
----------------------------------------
Author: Antigravity AI Assistant
Role: Senior Machine Learning & Computer Vision Engineer

This is the main driver script for the AI Virtual Mouse project.
It opens the webcam feed, flips the image horizontally for natural mirroring,
feeds frames into HandDetector, utilizes GestureController for mouse mapping,
renders a premium semi-transparent HUD overlay on screen, and handles exit keys
and PyAutoGUI fail-safes.
"""

import cv2
import time
import pyautogui
from hand_detector import HandDetector
from gesture_controller import GestureController


def run_virtual_mouse():
    # 1. Initialize Webcam
    # We use webcam index 0 by default. Adjust if using external webcams.
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Could not access the webcam. Please check connection and permissions.")
        return
        
    # Set desired resolution
    target_w, target_h = 640, 480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
    
    # Read actual dimensions configured by OpenCV/driver
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Webcam initialized at resolution: {frame_w}x{frame_h}")
    
    # 2. Instantiate Detector and Controller
    detector = HandDetector(max_hands=1, detection_con=0.75, track_con=0.75)
    # Smoothing factor: 5.0 (good balance of speed and stability)
    controller = GestureController(frame_w=frame_w, frame_h=frame_h, smooth_factor=5.0)
    
    p_time = 0
    action_text = "Initializing"
    
    print("\n=======================================================")
    print("             AI VIRTUAL MOUSE RUNNING                  ")
    print("=======================================================")
    print("Instructions:")
    print("  - Move Cursor: Raise Index Finger ONLY.")
    print("  - Left Click / Drag: Pinch Index Finger & Thumb.")
    print("  - Right Click: Pinch Middle Finger & Thumb.")
    print("  - Double Click: Touch Index & Middle fingertips.")
    print("  - Scroll Up/Down: Two fingers up (Index & Middle) & move hand vertically.")
    print("  - Safety Abort: Move physical mouse cursor to any corner of the screen.")
    print("  - Quit: Press 'q' or 'Q' in the webcam window.")
    print("=======================================================\n")

    try:
        while True:
            success, img = cap.read()
            if not success:
                print("[WARNING] Frame capture failed. Retrying...")
                continue
                
            # Flip image horizontally for natural mirroring (Left hand movements go left on screen)
            img = cv2.flip(img, 1)
            
            # Detect hand landmarks
            img = detector.find_hands(img, draw=True)
            
            # Get landmark position list and bounding box
            lm_list, bbox = detector.find_position(img, draw=False)
            
            # Translate hand position into system-level mouse movements and clicks
            try:
                img, action_text = controller.process_hand(lm_list, detector, img)
            except pyautogui.FailSafeException:
                print("[WARNING] PyAutoGUI Fail-Safe triggered! (Cursor moved to screen corner). Exiting safely...")
                break
            
            # Calculate FPS
            c_time = time.time()
            fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
            p_time = c_time
            
            # 3. Draw Premium HUD Overlay
            # Copy original frame to draw transparent rectangle
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (frame_w, 65), (20, 20, 20), cv2.FILLED)
            cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
            
            # Text styling definitions
            font = cv2.FONT_HERSHEY_DUPLEX
            scale = 0.65
            thickness = 1
            
            # Overlay info
            cv2.putText(img, f"FPS: {int(fps)}", (20, 40), font, scale, (0, 255, 0), thickness, cv2.LINE_AA)
            cv2.putText(img, f"Status: {action_text}", (150, 40), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            cv2.putText(img, "Press 'Q' to Exit", (frame_w - 200, 40), font, scale, (100, 150, 255), thickness, cv2.LINE_AA)
            
            # Display frame
            cv2.imshow("AI Virtual Mouse - Camera Feed", img)
            
            # Monitor keypresses (Wait 1ms, check if 'q' is pressed)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("[INFO] Quit key 'q' pressed. Shutting down...")
                break
                
    except KeyboardInterrupt:
        print("[INFO] Keyboard interrupt detected. Shutting down...")
    finally:
        # Cleanup
        if controller.drag_active:
            pyautogui.mouseUp(button='left')
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete. Webcam and Windows released successfully.")


if __name__ == "__main__":
    run_virtual_mouse()
