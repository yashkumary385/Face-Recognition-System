import cv2
import numpy as np
dataset_path ="./dataset/"
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
face_data =[]
file_name = input("What Is Your Name ?  ")
skip=0
while True:
    ret , frame = cap.read()
    if ret == False:
        break
    
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.1,5)
    skip+=1
    for (x,y,w,h) in faces:
        offset = 5
        face_image = frame[x-offset:x+w+offset,y-offset:y+h+offset] # this cropts the image crops the face part of it 
        face_to_number = cv2.resize(face_image,(100,100)) # this converts image to number data 
        if skip %10 ==0: # take a frame of the face after skip gets to 10
            face_data.append(face_to_number)
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),1)  
    cv2.imshow("frames",frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("quitting")
        break
face_data=np.array(face_data) # to feed the model we need to convert list into an array
print(face_data.shape) #(4, 100, 100, 3) 4 is the number of the faces captured 100,100 is the size of height and width and 3 is the color channel

face_data = face_data.reshape(face_data.shape[0],-1) # (4,100,100,3) 100,100,3 gets flattened 4 stays 
# takes the number of images as rows and in this way Each row → one flattened image 
np.save(dataset_path +file_name ,face_data)
cap.release()
cv2.destroyAllWindows()