
import logging
import os
import math
from re import X
from operator import itemgetter
import sys
from unittest import defaultTestLoader
import matplotlib.pyplot as plt

import deepcs.testing
import deepcs.metrics
import deepcs.display
import deepcs.fileutils
import torch
import torch.optim
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import PIL.Image as Image
import glob
import PIL.Image as Image
from tqdm import tqdm
import models

import cv2

# classe pour utiliser onnx
"""class ONNXWrapper:
    def __init__(self, use_cuda, modelpath):
        self.device = torch.device("cuda") if use_cuda else torch.device("cpu")
        providers = []
        if use_cuda:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.inference_session = ort.InferenceSession(modelpath, providers=providers)

    def eval(self):
        pass

    def train(self):
        pass

    def __call__(self, torchX):
        output = self.inference_session.run(
            None, {self.inference_session.get_inputs()[0].name: torchX.cpu().numpy()}
        )[0]

        return torch.from_numpy(output).to(self.device)"""

# taille des patchs en inférence
tileS = 512

# verif cuda sur la machine 
use_cuda = True #torch.cuda.is_available()

# charge le model à utiliser pour les inférences
#model = ONNXWrapper(use_cuda, str("./logs/UNetmodeleTestJD1NRwlossbatchsize2imgsize4096/segmentation.onnx"))
i = "4"
device = torch.device("cuda")
file = "./logs/modeleTestJD1NRwloss10batchsize8imgsize512fold"+i+"/best_params.pt"
model = models.build_model("UNet", 2)
model.load_state_dict(torch.load(file))
model.to(device)

#taille des patchs
img_size = (tileS, tileS)

# augmentations à appliquer au patchs
faug = A.Compose(
    [
        A.Resize(*img_size),
        A.Normalize(mean=0.0, std=1.0),
        ToTensorV2(),
    ]
)

pred = []
recall = []
F1 = []
Acc = []
IoU = []
Nice2 = []
MCC = []

def inference(img_path, resMask = "results/", notMask = "testRes/", vr = "visualerror/"):
    ''' 
    effectue les inférences sur l'ensemble d'une image
    '''
    logging.info("Processing a single frame")

    #print("A")

    # chargement de l'image
    data =  np.array(Image.open(img_path), dtype=np.uint8)
    dataC = data.copy()
    mask = np.array(Image.open(img_path.replace("org", "bw").replace(".jpg", ".png")), dtype=np.uint8)
    if(len(mask.shape)>2):
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    #print("B")

    data2 = cv2.resize(data, dsize=(tileS, tileS), interpolation=cv2.INTER_CUBIC)

    # application des augmentations
    input_tensor = faug(image=data2)["image"]
    input_tensor = input_tensor.unsqueeze(dim=0).to(device)
    # inférence

    #print("C")
    output = model(input_tensor)
    #print("D")
    # resultat
    pred_semantics = output.argmax(axis=1)
    pred_semantics = pred_semantics.squeeze().cpu()

    pred_semantics = np.array(pred_semantics, dtype='uint8')

    pred_semantics = cv2.resize(np.array(pred_semantics), dsize=(data.shape[1], data.shape[0]), interpolation=cv2.INTER_CUBIC)

    """dataC[pred_semantics<=0] = (0, 0, 0)
    dataC[pred_semantics>0] = (255, 0, 0)
    dataC[mask>0] = (0, 0, 255)
    flemme = np.array(mask, dtype=np.int64)
    flemme -= pred_semantics
    dataC[flemme == 254] = (0, 255, 0) 
    dataC = cv2.cvtColor(dataC, cv2.COLOR_BGR2RGB)

    data[pred_semantics<=0] = (0, 0, 0) 
    data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)

    a, b = np.unique(flemme, return_counts=True)
    d = dict(zip(a, b))
    #print(d)

    if 254 not in d:
        d[254] = 0

    if -1 not in d:
        d[-1] = 0
    
    if 255 not in d:
        d[255] = 0

    global pred
    global recall
    global F1
    global Acc
    global IoU 
    global Nice2 
    global MCC

    pred.append(d[254]/(d[254]+d[-1]))
    recall.append(d[254]/(d[254]+d[255]))
    F1.append((2*d[254])/(2*d[254]+d[255]+d[-1]))
    Acc.append((d[0]+d[254])/(d[0]+d[254]+d[255]+d[-1]))
    IoU.append((d[254])/(d[254]+d[255]+d[-1]))
    Nice2.append((1/2)*(((d[-1])/(d[254]+d[-1]))+((d[255])/(d[254]+d[255]))))
    FME = 1000000
    P1=(d[254]+d[-1])/FME
    P2=(d[254]+d[255])/FME
    P3=(d[0]+d[-1])/FME
    P4=(d[0]+d[255])/FME
    MCC.append((((d[254]*d[0])/(FME**2))-((d[255]*d[-1])/(FME**2)))/(math.sqrt(P1*P2*P3*P4)))


    cols = pred_semantics.sum(axis=1)
    rows = pred_semantics.sum(axis=0)

    firstx = -1
    lastx = -1
    firsty = -1
    lasty = -1

    for x in range(len(cols)):
        if(cols[x]>0):
            if firstx<0:
                firstx = x
            else:
                lastx = x

    for y in range(len(rows)):
        if(rows[y]>0):
            if firsty<0:
                firsty = y
            else:
                lasty = y  """

    #pred_semantics = pred_semantics[firstx:lastx, firsty:lasty]  
    #data = data[firstx:lastx, firsty:lasty]        
    # sauvegarde du masque et de l'image + masque
    cv2.imwrite(img_path.replace("org", "results"+i).replace(".jpg", ".png"), pred_semantics*255)

    return data

def corpsDoss(path):
    '''
    programme principal pour un dossier
    '''
    logging.info("Inference")
    folder_path = path+"/"
    img_files = glob.glob(os.path.join(folder_path,'','*.jpg'))

    for img_path in tqdm(img_files):
        #print("inférence sur "+img_path)
        inf = inference(img_path).astype(np.uint8)
        #print("post_traitement")

    """moy_F1 = 0
    moy_pred = 0
    moy_recall = 0
    moy_Acc = 0
    moy_IoU = 0
    moy_Nice2 = 0
    moy_MCC = 0
    for i in range(len(F1)):
        moy_F1+=F1[i]
        moy_pred+=pred[i]
        moy_recall+=recall[i]
        moy_Acc+= Acc[i]
        moy_IoU+= IoU[i]
        moy_Nice2+= Nice2[i]
        moy_MCC+= MCC[i]
    moy_F1/=len(F1)
    moy_pred/=len(F1)
    moy_recall/=len(F1)
    moy_Acc/=len(F1)
    moy_IoU/=len(F1)
    moy_Nice2/=len(F1)
    moy_MCC/=len(F1)

    print("F1 : " + str(round(moy_F1, 4)))
    print("Precision : " + str(round(moy_pred, 4)))
    print("Recall : " + str(round(moy_recall, 4)))
    print("Accuracy : " + str(round(moy_Acc, 4)))
    print("IoU : " + str(round(moy_IoU, 4)))
    print("Nice2 : " + str(round(moy_Nice2, 4)))
    print("MCC : " + str(round(moy_MCC, 4)))"""

def corpsFile(img_path):
    '''
    programme principal pour un fichier
    '''
    print("inférence sur "+img_path)
    inf = inference(img_path).astype(np.uint8)
    print("post_traitement")

    

if __name__ == "__main__":
    # test2()
    if len(sys.argv)<2:
        print("problème dans les paramètres, pour utiliser ce programme, \n inference6.py <dossier/fichier à traiter>")
        exit(0)
    
    if(".jpg" in sys.argv[1]):
        corpsFile(sys.argv[1])
    else:
        if(".png" in sys.argv[1]):
            print("problème dans les paramètres, l'image doit être au format .tif")
        corpsDoss(sys.argv[1])
