#imports
from tokenize import Double
import torch, detectron2
from detectron2.utils.logger import setup_logger
setup_logger()

import numpy as np
import os, json, cv2, random
import glob
import argparse
import pathlib
import os
from tqdm import tqdm
from re import X
from random import sample
from multiprocessing import Pool

# detectron2 utils
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.structures import BoxMode
from detectron2.engine import DefaultTrainer
from detectron2.projects.point_rend import ColorAugSSDTransform, add_pointrend_config
from detectron2.utils.visualizer import ColorMode
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
import detectron2.data.transforms as T

# validation set
val = []

# size of traning set
trainSize = 0

def dts(dir, cfold, fold):

    # dir
    dir = os.path.join(dir, "jsons")
    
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

# prepares data for any task
def get_wood_dicts(i_dir, fold):

    # load jsons ground truth
    dt = dts(i_dir, fold, 5)
    img_files = dt[0]
    dataset_dicts = []
    print("loading dataset")

    global val, trainSize

    # creating validation set
    val = dt[1]

    # creating training set
    img_files =  [i for i in img_files if i not in val]
    trainSize = len(img_files)

    # for each jsons
    for img_dir in tqdm(img_files):
        json_file = os.path.join(img_dir)

        # open json
        with open(json_file) as f:
            imgs_anns = json.load(f)

        # get fields
        for idx, v in enumerate(imgs_anns.values()):
            record = {}
            
            # get associated image path
            filename = os.path.join(i_dir, 'org', v["filename"])
            height, width = cv2.imread(filename).shape[:2]
            
            # path
            record["file_name"] = filename

            # doesn't matter
            record["image_id"] = idx

            # height
            record["height"] = height

            # width
            record["width"] = width
        
            # mask
            annos = v["regions"]
            objs = []

            # get mask properties
            for _, anno in annos.items():
                assert not anno["region_attributes"]

                # polygon
                anno = anno["shape_attributes"]

                # list of points values on x axis
                px = anno["all_points_x"]

                # list of points values on y axis
                py = anno["all_points_y"]

                # creation of points
                poly = [(x + 0.5, y + 0.5) for x, y in zip(px, py)]
                poly = [p for x in poly for p in x]

                # box attribute (relevant for instance segmentation)
                obj = {
                    "bbox": [np.min(px), np.min(py), np.max(px), np.max(py)],
                    "bbox_mode": BoxMode.XYXY_ABS,
                    "segmentation": [poly],
                    "category_id": 0,
                }
                objs.append(obj)
            record["annotations"] = objs

            # add to training set
            dataset_dicts.append(record)
    return dataset_dicts

# registers the dataset
def register(d, ratio): 
    DatasetCatalog.register("wood_train", lambda d=d: get_wood_dicts(d, ratio))
    MetadataCatalog.get("wood_train").set(thing_classes=["wood"])

# used to debug and verify if the jsons matches with the images
def tryDataset(dir):
    wood_metadata = MetadataCatalog.get("wood_train")
    wood_metadata.thing_colors = [(0, 0, 255)]
    dataset_dicts = get_wood_dicts(dir, 1)
    for d in tqdm(dataset_dicts):
        img = cv2.imread(d["file_name"])
        visualizer = Visualizer(img[:, :, ::-1], metadata=wood_metadata, scale=1, instance_mode=ColorMode.SEGMENTATION)
        out = visualizer.draw_dataset_dict(d)
        #cv2.namedWindow("ah", cv2.WINDOW_NORMAL)
        #cv2.resizeWindow("ah", 700, 700)
        fn = str(d["file_name"])
        #cv2.imshow("ah", out.get_image()[:, :, ::-1])
        #cv2.waitKey(0)
        cv2.imwrite(fn.replace("org", "verification"), out.get_image()[:, :, ::-1])


# create pointRend model ready to be trained with given starting weight
def PointRend(args):
    global trainSize

    # creation of cfg
    cfg = get_cfg()

    # mandatory for pointRend
    add_pointrend_config(cfg)

    # get specs
    cfg.merge_from_file("projects/PointRend/configs/InstanceSegmentation/pointrend_rcnn_X_101_32x8d_FPN_3x_coco.yaml")
    
    # train dataset (relevant only to train)
    cfg.DATASETS.TRAIN = ("wood_train",)
    cfg.DATASETS.TEST = ()

    # nb GPU to put on the upcomming task
    cfg.DATALOADER.NUM_WORKERS = args.num_workers

    # loading pretrained weights
    cfg.MODEL.WEIGHTS = "projects/PointRend/model_final_ba17b9.pkl" if not os.path.exists(os.path.join(args.logdir,str(args.model)+str(args.logname),"model_final.pth")) else os.path.join(args.logdir,str(args.model)+str(args.logname),"model_final.pth")

    # set batch size
    cfg.SOLVER.IMS_PER_BATCH = args.batch_size

    # set learning rate
    cfg.SOLVER.BASE_LR = args.base_lr

    # set max number of iter per epoch
    cfg.SOLVER.MAX_ITER = (trainSize//args.batch_size)+1
    cfg.SOLVER.STEPS = []        

    # ROI head size
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = args.batch_size_per_img

    # nb class
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.POINT_HEAD.NUM_CLASSES = 1

    os.makedirs(args.logdir, exist_ok=True)
    # checkpoints dir
    cfg.OUTPUT_DIR = os.path.join(args.logdir, args.model+args.logname)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    return cfg

def MRCNN(args):
    global trainSize

    # creation of cfg
    cfg = get_cfg()

    # get specs
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml"))
    
    # train dataset (relevant only to train)
    cfg.DATASETS.TRAIN = ("wood_train",)
    cfg.DATASETS.TEST = ()
    
    # nb GPU to put on the upcomming task
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    
    # loading pretrained weights
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml") if not os.path.exists(os.path.join(args.logdir,str(args.model)+str(args.logname),"model_final.pth")) else os.path.join(args.logdir,str(args.model)+str(args.logname),"model_final.pth")
    
    # set batch size
    cfg.SOLVER.IMS_PER_BATCH = args.batch_size
    
    # set learning rate
    cfg.SOLVER.BASE_LR = args.base_lr
    
    # set max number of iter per epoch
    cfg.SOLVER.MAX_ITER = (trainSize//args.batch_size)+1
    cfg.SOLVER.STEPS = []        
    
    # ROI head size
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = args.batch_size_per_img
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1

    os.makedirs(args.logdir, exist_ok=True)
    # checkpoints dir
    cfg.OUTPUT_DIR = os.path.join(args.logdir, args.model+args.logname)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    return cfg

# trains a given model
def train(cfg, args):
    print("epoch : 0") 
    # create trainer
    trainer = DefaultTrainer(cfg)

    # false if starting anew, else true
    print(os.path.exists(os.path.join(args.logdir,str(args.model)+str(args.logname),"model_final.pth")))
    trainer.resume_or_load(resume=False if not os.path.exists(os.path.join(args.logdir,str(args.model)+str(args.logname),"model_final.pth")) else True)

    # train for x iterations
    #trainer.train()

    # validation
    #validate(cfg, args)
    
    global trainSize

    predF1 = 0

    #cfg.SOLVER.MAX_ITER += 20000

    # for each epoch
    for i in range(args.nepochs):
        # update max iter
        cfg.SOLVER.MAX_ITER += (trainSize//args.batch_size)+1
        print("epoch : "+str(i+1)) 

        # new trainer
        trainer = DefaultTrainer(cfg)

        # load checkpoint
        trainer.resume_or_load(resume=True)

        # resume training
        trainer.train()

        # validation
        f1 = validate(cfg, args)

        # if validation results better than the previous one, save
        if(f1>predF1):
            print("BETTER model saved at "+os.path.join(cfg.OUTPUT_DIR, "validatedmodel.pth"))
            predF1=f1
            torch.save(trainer.model.state_dict(), os.path.join(cfg.OUTPUT_DIR, "validatedmodel.pth"))
        
        if(i>30 and i%10==0):
            cfg.SOLVER.BASE_LR /= 10

# infer and computes F1 using GT
def testVal(filename, predictor):

    # GT path
    filenameMask = filename.replace("org", "bw").replace(".jpg", ".png")

    # load image at filename
    im = cv2.imread(filename)

    # load GT
    imMask = cv2.imread(filenameMask)
    imMask = cv2.cvtColor(imMask, cv2.COLOR_BGR2GRAY)

    # inference
    outputs = predictor(im)

    # get binary mask from semantic segmentation
    res = outputs['instances'][outputs['instances'].pred_classes==0].pred_masks.cpu().numpy().astype(int)
    res = np.swapaxes(res,0,2)
    res = np.swapaxes(res,0,1)
    res = res[:, :, :1]
    res = np.squeeze(res)

    # if at least one object has been detected
    if(len(res.shape)<=2):

        # compute TP, FP, FN, TN
        flemme = np.array(imMask, dtype=np.int64)
        flemme -= res

        # get TP, FP, FN, TN values
        a, b = np.unique(flemme, return_counts=True)
        d = dict(zip(a, b))

        # compute F1
        if 254 in d.keys():
            if -1 in d.keys():
                if 255 in d.keys():
                    return ((2*d[254])/(2*d[254]+d[255]+d[-1]), res, outputs)
                else:
                    return ((2*d[254])/(2*d[254]+d[-1]), res, outputs)
            else:
                if 255 in d.keys():
                    return ((2*d[254])/(2*d[254]+d[255]), res, outputs)
                else:
                    return (1, res, outputs)
    else:
        res = np.zeros((res.shape[0], res.shape[1]), dtype=np.uint8)
    return (0, res, outputs)

# test
def test(cfg, args):

    # get directory
    dir = args.datadir

    # load modelvalidate
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, args.pth_name)

    # threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7

    # create predictor
    predictor = DefaultPredictor(cfg)

    # not really relevant
    wood_metadata = MetadataCatalog.get("wood_train")

    # get test set
    dataset_dicts = get_wood_dicts(dir, args.ratio)

    F1 = []

    print("tests")

    # for each images in the test set
    for d in tqdm(dataset_dicts):
        filename = os.path.join(d["file_name"])  

        # compute F1 and resulting mask  
        f, res, outputs = testVal(filename, predictor)
        F1.append(f)
        im = cv2.imread(filename)
        v = Visualizer(im[:, :, ::-1],
                    metadata=wood_metadata, 
                    scale=0.5, 
                    instance_mode=ColorMode.IMAGE_BW
        )
        
        # good looking output, not using it anymore tho
        out = v.draw_instance_predictions(outputs["instances"].to("cpu"))

        fn = str(d["file_name"])

        # save resulting mask
        cv2.imwrite(fn.replace("org", "results").replace(".jpg",".png"), np.array(res*255, dtype=int))

    # compute F1 average
    moy_F1 = 0
    for i in range(len(F1)):
        moy_F1+=F1[i]
    moy_F1/=len(F1) if len(F1)>0 else 1
    print(len(F1))
    print("F1 = "+str(moy_F1))

# validation
def validate(cfg, args):

    # load checkpoint
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")

    # threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7

    # create predictor
    predictor = DefaultPredictor(cfg)

    print("validation")

    global val

    F1 = []

    val = sorted(val)
    
    # for each image in validation set
    for img_dir in tqdm(val):
        json_file = os.path.join(img_dir)
        with open(json_file) as f:
            imgs_anns = json.load(f)

        for _, v in enumerate(imgs_anns.values()):
            filename = os.path.join(str(args.datadir).replace("d","t"), 'org', v["filename"])
            #print(filename)
            # compute F1 (no point in keeping the rest)
            f, _, _ = testVal(filename, predictor)
            F1.append(f)

    # compute F1 average
    moy_F1 = 0
    for i in range(len(F1)):
        moy_F1+=F1[i]
    moy_F1/=len(F1) if len(F1)>0 else 1
    print("F1 = "+str(moy_F1))

    return moy_F1

# debug function to test the annotated dataset using jsons
def debug(cfg, args):
    tryDataset(args.datadir)

def write_res(out):
    # get mask
    res = out[0]
    img_orig = out[2]
    name = out[1]

    if(res.shape[0]>0):

        res = np.swapaxes(res,0,2)
        res = np.swapaxes(res,0,1)

        rex = np.zeros((res.shape[0], res.shape[1]))
        for i in range(res.shape[2]):
            rex += res[:, :, i]
        res = res[:, :, :1]
        res = np.squeeze(res)

        res = res.astype(np.uint8)

        # comment if evaluation as it is post treatment
        """output = cv2.connectedComponentsWithStats(res, 8, cv2.CV_32S)
        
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
        res = (np.ones(res.shape)-res).astype(np.uint8)

        # mask segmentation
        img_orig[res==0] = (0, 0, 0)"""

        # save both outputs
        cv2.imwrite(name.replace("org", "noAnnotRes"), img_orig)
        print(res.shape)
        print(name.replace("org", "results").replace(".jpg", ".png"))
        cv2.imwrite(name.replace("org", "results").replace(".jpg", ".png"), np.array(res*255, dtype=int))

# inference
def inference(cfg, args):

    # path
    dir = args.datadir

    # load model
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, args.pth_name)

    # threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7

    # create predictor
    predictor = DefaultPredictor(cfg)

    # no point
    wood_metadata = MetadataCatalog.get("wood_train")
    print("inferences")

    # get every image in the folder
    img_files = glob.glob(os.path.join(dir,'org','*.*'))

    # for each not annotated images
    for d in tqdm(img_files):    
        im = cv2.imread(d, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)

        # compute mask
        outputs = predictor(im)
        v = Visualizer(im[:, :, ::-1],
                    metadata=wood_metadata, 
                    scale=0.5, 
                    instance_mode=ColorMode.IMAGE_BW
        )

        # get mask
        res = outputs['instances'][outputs['instances'].pred_classes==0].pred_masks.cpu().numpy().astype(int)
        
        write_res([res, d, im])


# inference
def batch_inference(cfg, args):

    # path
    dir = args.datadir

    # load model
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, args.pth_name)

    # threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7

    model = build_model(cfg)
    model_dict = torch.load(os.path.join(cfg.OUTPUT_DIR, args.pth_name))
    model.load_state_dict(model_dict['model'] )
    model.train(False) 

    # no point
    wood_metadata = MetadataCatalog.get("wood_train")
    print("inferences")

    # get every image in the folder
    img_files = glob.glob(os.path.join(dir,'testicle','*'))

    aug = T.ResizeShortestEdge(
        [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST], cfg.INPUT.MAX_SIZE_TEST
    )

    #print(torch.cuda.memory_allocated())

    for j in tqdm(range(0, len(img_files), args.batch_size)):
        img_origs = []
        inputs = []
        # for each not annotated images
        #print("load")

        torch.cuda.empty_cache()
        #print(torch.cuda.memory_allocated())


        for welp in range(j, min(j+args.batch_size, len(img_files)), 1):   
            d = img_files[welp] 
            im = cv2.imread(d)
            img_origs.append((d,im))
            h, w = im.shape[:2]
            im = aug.get_transform(im).apply_image(im)

            img = np.transpose(im,(2,0,1))

            img_tensor = torch.from_numpy(img)
            inputs.append({"image":img_tensor, "height":h, "width":w})
            del img_tensor


        # compute mask
        #print(inputs)
        out = model(inputs)
        out2 = []

        i=0
        for outputs in out:
            res = outputs['instances'][outputs['instances'].pred_classes==0].pred_masks.cpu().numpy().astype(int)
            out2.append((res, img_origs[i][0], img_origs[i][1]))
            i+=1

        #print(os.cpu_count())
        pool = Pool(min(args.batch_size,os.cpu_count()))
        pool.map(write_res, out2)
        #print("write")

        for outputs in out:
            del outputs
        for inp in inputs:
            del inp
        for outputs in out2:
            del outputs
        del out
        del out2
        del inputs
        
        

if __name__ == "__main__":

    # list of supported models in this program
    available_models = {"PointRend" : PointRend, "Mask_R-CNN" : MRCNN}

    parser = argparse.ArgumentParser()

    # choice of function to execute 
    parser.add_argument("command", choices=["train", "test", "debug", "inference", "batch_inference"], default="train")

    # dir to save model
    parser.add_argument("--logdir", type=pathlib.Path, default="logs")

    # dir of dataset
    parser.add_argument("--datadir", type=pathlib.Path, default='../DATA2')

    # nb of GPU on task
    parser.add_argument("--num_workers", type=int, default=0)

    # batch size
    parser.add_argument("--batch_size", type=int, default=2)

    # model
    parser.add_argument("--model", choices=available_models, default="PointRend")

    # Training parameters

    # name of model
    parser.add_argument("--logname", type=str, default="modeleTest1")

    # ratio training Val
    parser.add_argument("--ratio", type=int, default=0)

    # nb of epochs 
    parser.add_argument("--nepochs", type=int, default=30)

    # learning rate
    parser.add_argument("--base_lr", type=float, default=0.00025)

    # ROI size
    parser.add_argument("--batch_size_per_img", type=int, default=512)

    # Inference parameters

    # not using it in the end
    parser.add_argument("--test_dir", type=pathlib.Path, default="test_dataset")

    # name of the .pth file to use 
    parser.add_argument("--pth_name", type=pathlib.Path, default="model_final.pth")

    args = parser.parse_args()

    # register dataset
    register(args.datadir, args.ratio)

    # get desired model
    model = available_models[args.model]

    # prepare said model
    cfg = model(args)
    
    # execute desired function
    exec(f"{args.command}(cfg, args)")
