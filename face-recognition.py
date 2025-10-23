import cv2
import os
import numpy as np
from sklearn.svm import SVC
dataset_loc = "./dataset/"
labels=[]
faces=[]
names={}
class_id =0
# making train and test dataset 
for fx in os.listdir(dataset_loc):
    if fx.endswith(".npy"):
        names[class_id] = fx[:-4]
        face_data = np.load(dataset_loc + fx)
        faces.append(face_data)
        # print(face_data)
        
        target = class_id*np.ones(face_data.shape[0],) # making labels of the faces 1 d ones array 
        labels.append(target)
        class_id += 1
        
# print(labels)     
# print(faces[0].shape)  # (2, 30000) 2 are the number of the faces 30000 is the flattened that we made 

# print(faces[1].shape) # (4, 30000)
# print(faces[2].shape)  

X = np.concatenate(faces,axis=0) #(6,30000) joins the data vertically
# print(X.shape)
y= np.concatenate(labels,axis=0).astype(int)
print(y)


# svc = SVC()
# svc.fit()

        
