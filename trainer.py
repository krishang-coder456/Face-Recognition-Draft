import cv2
import numpy as np
from PIL import Image
import os

path = 'dataset' # assigning the path to the variable 'path'
recognizer = cv2.face.LBPHFaceRecognizer_create() # creating the face recognizer
detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') # classifying the cascade

def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)] # creating the complete path
    faceSamples = [] # will store face images
    ids = [] # will store corresponding face ids
    for imagePath in imagePaths:
        img = Image.open(imagePath).convert('L') # converting to grayscale
        img_numpy = np.array(img, 'uint8') # converting pictures to arrays as computers dont process pics
        id = int(os.path.split(imagePath)[-1].split('.')[1]) # splitting the path into four parts to get a list which contains ['user', 'student id', 'pic number', 'jpg]'
        faces = detector.detectMultiScale(img_numpy) # detecting the faces through arrays as computers understand arrays
        for (x,y,w,h) in faces:
            faceSamples.append(img_numpy[y:y+h, x:x+w]) # appendingthe face sample
            ids.append(id) # appending the corresponding ids
    return faceSamples, ids

faces, ids = getImagesAndLabels(path)
recognizer.train(faces, np.array(ids)) # training the model

if not os.path.exists('trainer'): # id path does not exist
    os.makedirs('trainer') # create the path names 'trainer'

recognizer.save('trainer/trainer.yml') # trainer.yml will consist of the trained model
print('Training Complete')