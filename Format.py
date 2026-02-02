import os
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify
from PIL import Image
import mysql.connector

app = Flask(__name__)

# MySQL Database Connection
def connect_db():
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="mad@123",
            database="face"
        )
        return conn
    except mysql.connector.Error as err:
        print(f"Error: {err}")
        return None

# Function to insert user data into the database
def insert_user_data(name, age):
    conn = connect_db()
    if conn is None:
        return None
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO user1 (Username, Age) VALUES (%s, %s)", (name, age))
        conn.commit()
        user_id = cursor.lastrowid
        return user_id
    except mysql.connector.Error as err:
        print(f"Error: {err}")
        return None
    finally:
        cursor.close()
        conn.close()

# Check if user or face already exists
def user_exists(name):
    conn = connect_db()
    if conn is None:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT ID FROM user1 WHERE Username = %s", (name,))
        user = cursor.fetchone()
        return user is not None
    except mysql.connector.Error as err:
        print(f"Error: {err}")
        return False
    finally:
        cursor.close()
        conn.close()

def face_exists(new_face):
    user_folder = 'Dex'
    for file_name in os.listdir(user_folder):
        if file_name.endswith('.jpg'):
            existing_face_path = os.path.join(user_folder, file_name)
            existing_face = cv2.imread(existing_face_path, cv2.IMREAD_GRAYSCALE)
            if is_same_face(new_face, existing_face):
                return True
    return False

def is_same_face(face1, face2):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("classifier.xml")

    known_faces = [face1]
    known_labels = [0]

    recognizer.train(known_faces, np.array(known_labels))

    label, confidence = recognizer.predict(face2)
    return confidence < 100

# Generate Dataset with MySQL Integration
def generate_dataset(user_id):
    face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    def face_cropped(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            return None
        for (x, y, w, h) in faces:
            cropped_face = img[y:y + h, x:x + w]
        return cropped_face

    cap = cv2.VideoCapture(0)
    img_id = 0

    user_folder = os.path.join('Dex', f"user.{user_id}")
    if not os.path.exists(user_folder):
        os.makedirs(user_folder)

    while img_id < 100:
        ret, frame = cap.read()
        if not ret:
            break
        face = face_cropped(frame)
        if face is not None:
            img_id += 1
            face = cv2.resize(face, (200, 200))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            file_name_path = os.path.join(user_folder, f"user.{user_id}.{img_id}.jpg")
            cv2.imwrite(file_name_path, face)

    cap.release()

# Train Classifier
def train_classifier(data_dir):
    path = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]
    faces = []
    ids = []

    for image in path:
        img = Image.open(image).convert('L')
        imageNp = np.array(img, 'uint8')
        id = int(os.path.split(image)[1].split(".")[1])
        faces.append(imageNp)
        ids.append(id)

    ids = np.array(ids)
    clf = cv2.face.LBPHFaceRecognizer_create()
    clf.train(faces, ids)
    clf.write("classifier.xml")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/enroll', methods=['GET', 'POST'])
def enroll():
    if request.method == 'POST':
        name = request.form['name']
        age = request.form['age']

        # Capture a face image to check if it already exists
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return "Error capturing image", 500
        
        new_face = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Check if the user already exists in the database or if the face exists in Dex folder
        if user_exists(name) or face_exists(new_face):
            return jsonify({'error': 'User or face already exists in the database or folder'}), 400
        
        user_id = insert_user_data(name, age)
        if user_id is not None:
            generate_dataset(user_id)
            train_classifier('Dex')
            return redirect(url_for('index'))
        else:
            return "Error enrolling user", 500
    return render_template('enroll.html')

@app.route('/recognize', methods=['GET'])
def recognize():
    faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    clf = cv2.face.LBPHFaceRecognizer_create()
    clf.read("classifier.xml")

    cap = cv2.VideoCapture(0)
    while True:
        ret, img = cap.read()
        if not ret:
            break

        gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features = faceCascade.detectMultiScale(gray_image, 1.1, 10)
        for (x, y, w, h) in features:
            id, pred = clf.predict(gray_image[y:y + h, x:x + w])
            confidence = int(100 * (1 - pred / 300))

            if confidence > 75:
                conn = connect_db()
                if conn is None:
                    return "Database connection error", 500
                try:
                    cursor = conn.cursor()
                    cursor.execute("SELECT Username FROM user1 WHERE ID = %s", (id,))
                    result = cursor.fetchone()
                    name = result[0] if result else "Unknown"
                    cv2.putText(img, name, (x, y - 5), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 1, cv2.LINE_AA)
                finally:
                    cursor.close()
                    conn.close()
            else:
                cv2.putText(img, "Unknown", (x, y - 5), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 0, 255), 1, cv2.LINE_AA)

        cv2.imshow("Face Recognition", img)

        if cv2.waitKey(1) == 13:  # Press 'Enter' to exit
            break

    cap.release()
    cv2.destroyAllWindows()
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)