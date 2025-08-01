from ultralytics import YOLO
import glob
import os
import cv2
from tqdm import tqdm
import numpy as np
import torch

i = "5"
dir = "runs/segment/"+i+"/weights/"

if __name__ == '__main__':
    # Use the model
    model = YOLO(dir+"best.pt")
    #model.conf = 0.00005
    img_files = sorted(glob.glob(os.path.join('../true_test','org','*.jpg')))

    for imgp in tqdm(img_files):
        #if not os.path.isfile(imgp.replace(".jpg", ".png").replace("org", "results"+i)):
            img= cv2.imread(imgp, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
            results = model.predict(source=img.copy(), save=True, save_txt=False, stream=True)
            for result in results:
                if result.masks is not None:
                    # get array results
                    #print(imgp)
                    #print(imgp.replace(".jpg", ".png").replace("org", "results"+i))
                    masks = result.masks.data
                    boxes = result.boxes.data
                    # extract classes
                    clss = boxes[:, 5]
                    # get indices of results where class is 0 (people in COCO)
                    people_indices = torch.where(clss == 0)
                    # use these indices to extract the relevant masks
                    people_masks = masks[people_indices]
                    # scale for visualizing results
                    people_mask = torch.any(people_masks, dim=0).int()
                    # save to file
                    res = cv2.resize(people_mask.cpu().numpy().astype(np.uint8), dsize=(img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)

                    """output = cv2.connectedComponentsWithStats(res, 8, cv2.CV_32S)

                    #print(output)
                
                    labels = output[1]
                    stats = output[2]

                    maxi = 0
                    maxL = 0
                    for i in range(1, len(stats), 1):
                        if(stats[i][4]>maxi):
                            maxi = stats[i][4]
                            maxL = i

                    #print(maxL)
                    res[labels!=maxL]=0

                    res = (np.ones(res.shape)-res).astype(np.uint8)

                    output = cv2.connectedComponentsWithStats(res, 8, cv2.CV_32S)

                    labels = output[1]
                    stats = output[2]

                    xa = stats[0][0]
                    xA = xa + stats[0][2]
                    ya = stats[0][1]
                    yA = ya + stats[0][3]

                    supp = []

                    for i in range(1, len(stats), 1):

                        x1 = stats[i][0]
                        x2 = x1 + stats[i][2]
                        y1 = stats[i][1]
                        y2 = y1 + stats[i][3]

                        if(xa<x1 and ya<y1 and xA>x2 and yA>y2):
                            supp.append(i)
                    
                    for s in supp:
                        res[labels==s]=0

                    #print(stats)
                    res = (np.ones(res.shape)-res).astype(np.uint8)"""

                    cv2.imwrite(imgp.replace(".jpg", ".png").replace("org", "results"+i), res*255)
                else:
                     cv2.imwrite(imgp.replace(".jpg", ".png").replace("org", "results"+i), np.zeros((img.shape[0], img.shape[1])))
                
