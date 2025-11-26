import cv2
import pyttsx3
import threading
import speech_recognition as sr
import face_recognition
from ultralytics import YOLO
import numpy as np
import os
import time

# -------------------------------
# 1. Initialize Text-to-Speech
# -------------------------------
engine = pyttsx3.init(driverName='sapi5')
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

def speak(text):
    print("Assistant:", text)
    engine.say(text)
    engine.runAndWait()

def speak_async(text):
    threading.Thread(target=speak, args=(text,), daemon=True).start()

# -------------------------------
# 2. Voice Command Recognition
# -------------------------------
def listen_command():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        audio = r.listen(source, phrase_time_limit=5)
    try:
        command = r.recognize_google(audio).lower()
        print("You said:", command)
        return command
    except sr.UnknownValueError:
        speak_async("Sorry, I didn’t catch that.")
    except sr.RequestError:
        speak_async("Network error.")
    return ""

# -------------------------------
# 3. Load Known Faces
# -------------------------------
def load_known_faces(dataset_path=r"D:\Face_Re\known_faces"):
    known_encodings = []
    known_names = []
    
    for person in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person)
        
        if not os.path.isdir(person_path):
            continue
        
        for file in os.listdir(person_path):
            img_path = os.path.join(person_path, file)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(person)
    
    return known_encodings, known_names

# -------------------------------
# 4. Face + Object Detection Loop
# -------------------------------
def recognize_faces_and_objects(known_encodings, known_names):
    cap = cv2.VideoCapture(0)
    model = YOLO("yolov8n.pt")  # YOLO model

    last_face_spoken = ""
    last_face_time = 0
    last_obj_spoken = ""
    last_obj_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_messages = []  # collect messages per frame
        
        # ----- FACE RECOGNITION -----
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, faces)

        for face_encoding, face_location in zip(encodings, faces):
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            name = "Unknown"
            if True in matches:
                best_match_index = np.argmin(face_recognition.face_distance(known_encodings, face_encoding))
                name = known_names[best_match_index]

                # Speak only if not repeated within 3 seconds
                if name != last_face_spoken or time.time() - last_face_time > 3:
                    frame_messages.append(f"{name} is in front of you")
                    last_face_spoken = name
                    last_face_time = time.time()

            top, right, bottom, left = face_location
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # ----- OBJECT DETECTION -----
        results = model.predict(frame, verbose=False)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = box.conf[0]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                # Speak only if not repeated within 2 seconds
                if label != last_obj_spoken or time.time() - last_obj_time > 2:
                    frame_messages.append(f"I see a {label}")
                    last_obj_spoken = label
                    last_obj_time = time.time()

        # Speak once for this frame
        if frame_messages:
            speak_async(". ".join(frame_messages))

        # Show frame
        cv2.imshow("Face + Object Detection", frame)

        # Voice commands while camera runs
        key = cv2.waitKey(1) & 0xFF
        if key == ord('v'):
            command = listen_command()
            if "your name" in command:
                speak_async("I am your assistant Shraddha.")
            elif "hello" in command or "hi" in command:
                speak_async("Hello, how can I help you?")
            elif "stop" in command:
                speak_async("Goodbye")
                break
        elif key == ord('q'):
            speak_async("Camera closed")
            break

    cap.release()
    cv2.destroyAllWindows()

# -------------------------------
# 5. Start
# -------------------------------
speak_async("Hi Shraddha, I am your assistant.")
known_encodings, known_names = load_known_faces()
recognize_faces_and_objects()
