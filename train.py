import cv2
import requests
from ultralytics import YOLO

# --- CONFIGURATION ---
ESP_IP = "http://10.113.112.191" # Unga ESP IP
model = YOLO('runs/classify/train/weights/best.pt')
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

current_state = "move" 
last_sent_state = ""

def control_car(action):
    global last_sent_state
    if action != last_sent_state:
        try:
            # 0.05s timeout camera lag-ah thavirkum
            requests.get(f"{ESP_IP}/{action}", timeout=0.05)
            last_sent_state = action
            print(f"ESP32 Status: {action.upper()}")
        except:
            pass

while True:
    ret, frame = cap.read()
    if not ret: break

    results = model.predict(frame, verbose=False)
    result = results[0]
    
    predicted_class = result.names[int(result.probs.top1)]
    confidence = float(result.probs.top1conf)
    
    # Percentage calculation for display
    conf_percentage = int(confidence * 100)

    # --- THE LOGIC (Stop if Crack & Confidence >= 0.7) ---
    if predicted_class.lower() == 'crack' and confidence >= 0.7:
        current_state = "stop"
        label = f"CRACK! {conf_percentage}%"
        color = (0, 0, 255) # Red
    else:
        current_state = "move"
        label = f"CLEAR {conf_percentage}%"
        color = (0, 255, 0) # Green

    control_car(current_state)

    # UI Display
    cv2.putText(frame, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    cv2.imshow("Railway System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        control_car("stop")
        break

cap.release()
cv2.destroyAllWindows()