import cv2
import os

cam = cv2.VideoCapture(0) # capturing the video
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml') # setting the cascade classifier
face_id = input('Enter student ID:- ')
count = 0

if not os.path.exists('dataset'): # if the path does not exist
    os.makedirs('dataset') # making the path

while True:
    ret, img = cam.read() # getting the frame
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # converting frame color to gray scale
    faces = face_detector.detectMultiScale(gray, 1.3, 5) # detects the face
    for (x,y,w,h) in faces:
        count += 1
        cv2.imwrite(f'dataset/User.{face_id}.{count}.jpg', gray[y:y+h, x:x+w]) # writing the face in the directory
        cv2.rectangle(img, (x,y), (x+w, y+h), (255, 0, 0), 2) # creating a rectangle around the face
    cv2.imshow('image', img) # showing the image
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break
    elif count >= 50:
        break

cam.release()
cv2.destroyAllWindows()