import cv2
import numpy as np
import face_recognition
import os
import csv
from datetime import datetime

# --- INSTRUCTIONS ---
# 1. Install required libraries:
#    pip install opencv-python numpy face-recognition
#
# 2. Create a folder named "known_faces" in the same directory as this script.
#
# 3. Inside "known_faces", add pictures of the people you want to recognize.
#    - Each person should have one clear picture.
#    - The filename of the picture MUST be the person's name (e.g., "elon_musk.jpg", "bill_gates.png").
#
# 4. Run this script:
#    python face_attendance.py
#
# 5. A window will open showing your webcam.
#    - Recognized faces will have their name displayed.
#    - Attendance will be logged in "attendance.csv".
#
# 6. Press 'q' to quit the program.
# ---

# Path to the folder containing known faces
KNOWN_FACES_DIR = "known_faces"
# File to log attendance
ATTENDANCE_LOG = "attendance.csv"

# --- 1. Load Known Faces ---
print("Loading known faces...")
known_face_encodings = []
known_face_names = []

# Check if the directory exists
if not os.path.exists(KNOWN_FACES_DIR):
    print(f"ERROR: Directory not found: {KNOWN_FACES_DIR}")
    print("Please create it and add face images as per the instructions.")
    exit()

for filename in os.listdir(KNOWN_FACES_DIR):
    image_path = os.path.join(KNOWN_FACES_DIR, filename)

    # Check if it's a file and a valid image
    if os.path.isfile(image_path) and filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        try:
            # Load the image
            image = face_recognition.load_image_file(image_path)

            # Get face encodings. We assume one face per image.
            # If no face is found, face_encodings_list will be empty.
            face_encodings_list = face_recognition.face_encodings(image)

            if face_encodings_list:
                encoding = face_encodings_list[0]

                # Get the name from the filename (e.g., "elon_musk.jpg" -> "elon_musk")
                name = os.path.splitext(filename)[0]

                known_face_encodings.append(encoding)
                known_face_names.append(name)
                print(f"Loaded face for {name}")
            else:
                print(f"Warning: No face found in {filename}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")

if not known_face_names:
    print("No known faces were loaded. Please check the 'known_faces' directory.")
    exit()

print("Face loading complete.")


# --- 2. Function to Mark Attendance ---
def mark_attendance(name):
    """Logs the attendance of a person, ensuring they are only marked once per day."""
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now().strftime("%H:%M:%S")

    # Check if file exists to write header
    file_exists = os.path.isfile(ATTENDANCE_LOG)

    names_logged_today = set()

    # Read existing entries for today
    if file_exists:
        try:
            with open(ATTENDANCE_LOG, 'r', newline='') as f:
                reader = csv.reader(f)
                # Skip header if it exists
                try:
                    next(reader)
                except StopIteration:
                    pass  # File is empty

                for row in reader:
                    if len(row) >= 2 and row[1] == today:
                        names_logged_today.add(row[0])
        except Exception as e:
            print(f"Error reading {ATTENDANCE_LOG}: {e}")
            # If we can't read the file, we'll just overwrite it or start fresh
            pass

    # Write new entry if not already logged today
    if name not in names_logged_today:
        try:
            with open(ATTENDANCE_LOG, 'a', newline='') as f:
                writer = csv.writer(f)
                # Write header if file is new
                if not file_exists or os.path.getsize(ATTENDANCE_LOG) == 0:
                    writer.writerow(["Name", "Date", "Time"])

                writer.writerow([name, today, now])
                print(f"Attendance MARKED for {name} at {now}")
        except Exception as e:
            print(f"Error writing to {ATTENDANCE_LOG}: {e}")


# --- 3. Initialize Webcam and Process ---
print("Starting webcam...")
video_capture = cv2.VideoCapture(0)  # 0 is usually the default webcam

if not video_capture.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Initialize variables for processing
face_locations = []
face_encodings = []
face_names = []
process_this_frame = True  # Flag to process only every other frame to save resources

while True:
    # Grab a single frame of video
    ret, frame = video_capture.read()

    if not ret:
        print("Error: Failed to grab frame from webcam.")
        break

    # We process every other frame to speed things up
    if process_this_frame:
        # Resize frame of video to 1/4 size for faster face recognition processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
        # We need to check if the frame has 3 channels (color)
        if small_frame.shape[2] == 3:
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        else:
            # Handle grayscale frame if needed, though unlikely from webcam
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_GRAY2RGB)

        # --- FIX for dlib TypeError ---
        # Ensure the frame is a C-contiguous array in uint8 format, which dlib expects.
        # This resolves the "incompatible function arguments" error.
        rgb_small_frame_fixed = np.ascontiguousarray(rgb_small_frame, dtype=np.uint8)
        # --- END FIX ---

        # Find all the faces and face encodings in the current frame of video
        face_locations = face_recognition.face_locations(rgb_small_frame_fixed)
        face_encodings = face_recognition.face_encodings(rgb_small_frame_fixed, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            # Use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

                    # If recognized, mark attendance
                    mark_attendance(name)

            face_names.append(name)

    # Toggle the flag
    process_this_frame = not process_this_frame

    # --- 4. Display the results (this is the "interface") ---
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale back up face locations since the frame we detected in was scaled to 1/4 size
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Set color based on recognition
        if name == "Unknown":
            box_color = (0, 0, 255)  # Red for Unknown
        else:
            box_color = (0, 255, 0)  # Green for Known

        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)

        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), box_color, cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

    # Display the resulting image
    cv2.imshow('Face Attendance System (Press "q" to quit)', frame)

    # Hit 'q' on the keyboard to quit!
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 5. Release handle to the webcam ---
video_capture.release()
cv2.destroyAllWindows()
print("Attendance system stopped.")

