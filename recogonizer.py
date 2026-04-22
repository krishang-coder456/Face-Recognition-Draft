import cv2
import pandas as pd

recognizer = cv2.face.LBPHFaceRecognizer_create() # creating the recognizer
recognizer.read('trainer/trainer.yml') # reading the file which contains the trained model
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') # setting the cascade classifier
df = pd.read_csv('student_info.csv') # converting the csv file to a pandas table
cam = cv2.VideoCapture(0) # capturing video
font = cv2.FONT_HERSHEY_SIMPLEX # setting the font

while True:
    ret, img = cam.read() # reading the frame
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # converting to gray scale
    faces = faceCascade.detectMultiScale(gray, 1.2, 5) # this can detects multiple scales
    for (x,y,w,h) in faces:
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w]) # gives the id of the face detected and the confidence
        # if 'confidence' has a lesser value, it means it has reogonized the pic more and more value means it has not properly recogonized the img
        # if 'confidence' == 0, it is a perfect match; if confidence == 100, there is no match
        if confidence < 100:
            student = df[df['ID'] == id] # accessing the row with the id in the dataframe
            name = student['Name'].values[0] # fetching name
            age = student['Age'].values[0] # fetching age
            student_class = student['Class'].values[0] # fetching class
            display_text = f'{name}, Age: {age}, Class: {student_class}' # displaying text
        else: # if no match
            display_text = 'Unknown'
        cv2.rectangle(img, (x,y), (x+w, y+h), (0, 255, 0), 2) # creating a rectangle around face
        cv2.putText(img, display_text, (x, y-10), font, 0.7, (255,255,255), 2) # putting text
    cv2.imshow('Face Recognition', img) # showing the tab to user
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()