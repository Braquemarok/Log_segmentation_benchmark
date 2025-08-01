from transformers import AutoProcessor, AutoModelForUniversalSegmentation
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import requests
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image
import cv2
import glob
import os
from tqdm import tqdm
import argparse
import pathlib
import albumentations as A
import json

def OneFormer(p):
    path = p
    processor = AutoProcessor.from_pretrained("shi-labs/oneformer_coco_swin_large")
    model = AutoModelForUniversalSegmentation.from_pretrained("shi-labs/oneformer_coco_swin_large", is_training=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return (processor, model, device)

def dts(dir, cfold, fold):

    # dir
    dir = os.path.join(dir, "org")
    
    # for linux, not sorted by default
    files = sorted(os.listdir(dir))

    # removes copies of a same log
    oops = {}

    # detection of said duplicata
    for i in range(len(files)-1):
        if("FB" in files[i]):
            val = files[i+1].split("_")
            if val[0]+"_"+val[1] in files[i]:
                oops[files[i]]=files[i+1]

    #print(oops)
    # removal
    for k in oops:
        files.remove(oops[k])

    # validation set
    t1 = [os.path.join(dir, files[j]) for j in range(cfold, len(files), fold)]#files[:int(len(files)/3)]
    
    # training set
    d1 = []
    for x in range(fold):
        if x!=cfold:
            d1 += [os.path.join(dir, files[j]) for j in range(x, len(files), fold)]

    print(len(d1))
    print(len(t1))
    return (d1, t1)

class CustomDataset(Dataset):
    def __init__(self, processor, data, transform):
        self.processor = processor
        self.transform = transform
        self.img_files = data
        self.mask_files = []
        # masques
        for d in self.img_files:
            self.mask_files.append(d.replace("org", "bw").replace(".jpg", ".png")) 

    def __getitem__(self, idx):
        # load image

        img_path = self.img_files[idx]
        mask_path = self.mask_files[idx]

        data =  np.array(Image.open(img_path))
        #data = cv2.resize(data, dsize=(255, 255), interpolation=cv2.INTER_CUBIC)
        label = np.array(Image.open(mask_path))//255
        if(len(label.shape)>2):
            label = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)
        #label = cv2.resize(label, dsize=(255, 255), interpolation=cv2.INTER_CUBIC)

        if(data.shape[0]<data.shape[1]):
            data = np.rot90(m=data, k=1, axes=(1,0))
            label = np.rot90(m=label, k=1, axes=(1,0))
        
        t = self.transform(data.copy(), torch.from_numpy(label.copy()).float())

        # use processor to convert this to a list of binary masks, labels, text inputs and task inputs
        inputs = self.processor(images=t[0], segmentation_maps=t[1], task_inputs=["semantic"], return_tensors="pt")
        inputs = {k:v.squeeze() if isinstance(v, torch.Tensor) else v[0] for k,v in inputs.items()}

        return inputs

    def __len__(self):
        return len(self.img_files)

def train(args, cfg):

    processor = cfg[0]
    model = cfg[1]
    device = cfg[2]

    path = args.datadir

    processor.image_processor.num_text = model.config.num_queries - model.config.text_encoder_n_ctx

    dt = dts(path, args.current_fold, args.fold)

    train_aug = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            #A.RandomRotate90(),
        ]
    )

    def train_transforms(img, mask):
        aug = train_aug(image=np.array(img), mask=mask.numpy())
        return (aug["image"], aug["mask"])

    t_dataset = CustomDataset(processor, dt[0], train_transforms)
    v_dataset = CustomDataset(processor, dt[1], train_transforms)

    t_dataloader = DataLoader(t_dataset, batch_size=args.batch_size, shuffle=True)
    v_dataloader = DataLoader(v_dataset, batch_size=args.batch_size, shuffle=True)

    #optimizer = AdamW(model.parameters(), lr=args.base_lr)
    optimizer = SGD(model.parameters(), lr=args.base_lr, momentum=0.9)

    scheduler = ReduceLROnPlateau(optimizer, 'min')
    model.to(device)

    pred_loss = 10000000000

    for epoch in range(args.nepochs):
        model.train()
        train_loss, val_loss = [], []

        print(f"Epoch {epoch} | Training")
        for idx, batch in enumerate(tqdm(t_dataloader)):

            # zero the parameter gradients
            optimizer.zero_grad()

            batch = {k:v.to(device) for k,v in batch.items()}

            # forward pass
            outputs = model(**batch)

            # backward pass + optimize
            loss = outputs.loss
            train_loss.append(loss.item())
            loss.backward()

            if idx % 50 == 0:
                print("  Training loss: ", round(sum(train_loss)/len(train_loss), 6))

            optimizer.step()
        
        # Average train epoch loss
        train_loss = sum(train_loss)/len(train_loss)

        # Set model in evaluation mode
        model.eval()

        print(f"Epoch {epoch} | Validation")
        for idx, batch in enumerate(tqdm(v_dataloader)):
            with torch.no_grad():

                batch = {k:v.to(device) for k,v in batch.items()}
                
                # forward pass
                outputs = model(**batch)

                # backward pass + optimize
                loss = outputs.loss
                val_loss.append(loss.item())
                if idx % 50 == 0:
                    print("  Validation loss: ", round(sum(val_loss)/len(val_loss), 6))
        # Average validation epoch loss
        val_loss = sum(val_loss)/len(val_loss)
        # Print epoch losses
        print(f"Epoch {epoch} | train_loss: {train_loss} | validation_loss: {val_loss}")
        scheduler.step(val_loss)

        if val_loss<pred_loss:
            print("Better model, saving to logdir")
            torch.save(model.state_dict(), os.path.join(args.logdir, args.model+args.logname+".pth"))
            pred_loss = val_loss
        

def inference(args, cfg):

    processor = cfg[0]
    model = cfg[1]
    device = cfg[2]
    
    model.eval()
    model.model.is_training = False
    model.load_state_dict(torch.load(os.path.join(args.logdir, args.logname+".pth")))
    model.to(device)
    # load image

    img_files = glob.glob(os.path.join(args.datadir,'org','*.jpg'))

    for img in tqdm(img_files):
        image = Image.open(img)

        # prepare image for the model
        inputs = processor(images=image, task_inputs=["semantic"], return_tensors="pt").to(device)
        # forward pass (no need for gradients at inference time)
        with torch.no_grad():
            outputs = model(**inputs)

        # postprocessing
        semantic_segmentation = processor.post_process_semantic_segmentation(outputs, target_sizes=[image.size[::-1]])[0]

        cv2.imwrite(img.replace("org", "results").replace(".jpg", ".png"), np.array(semantic_segmentation.cpu().numpy()*255, dtype=int))



if __name__ == "__main__":

    # list of supported models in this program
    available_models = {"OneFormer" : OneFormer}

    parser = argparse.ArgumentParser()

    # choice of function to execute 
    parser.add_argument("command", choices=["train", "inference"], default="train")

    # dir to save model
    parser.add_argument("--logdir", type=pathlib.Path, default="logs")

    # dir of dataset
    parser.add_argument("--datadir", type=pathlib.Path, default='DATA2')

    # batch size
    parser.add_argument("--batch_size", type=int, default=2)

    # model
    parser.add_argument("--model", choices=available_models, default="OneFormer")

    # Training parameters

    # name of model
    parser.add_argument("--logname", type=str, default="modeleTest1")

    # ratio training Val
    parser.add_argument("--ratio", type=float, default=0)

    # nb of epochs 
    parser.add_argument("--nepochs", type=int, default=10)

    # learning rate
    parser.add_argument("--base_lr", type=float, default=5e-5)
    
    # number of folds
    parser.add_argument("--fold", type=int, default=5)

    # current folds
    parser.add_argument("--current_fold", type=int, default=0)

    # pretrained (jeanzay)
    parser.add_argument("--prtr", type=str, default="model/oneformer_coco_swin_large/")

    args = parser.parse_args()

    # get desired model
    model = available_models[args.model]

    cfg = model(args.prtr)
    
    # execute desired function
    exec(f"{args.command}(args, cfg)")