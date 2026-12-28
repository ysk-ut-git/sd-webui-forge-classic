import sys,os,time; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S); import boot,torch,numpy as np
from PIL import Image
from modules.shared import opts
from ultralytics import YOLO
import tempfile; f=tempfile.mkdtemp()+"/rand_yolo.pt"; torch.manual_seed(0); YOLO("yolov8n.yaml").save(f)
sys.path.insert(0,os.environ["AD"])
from lib_adetailer.detection import ultralytics as U
im=[Image.fromarray(np.random.default_rng(i).integers(0,255,(768+64*i,1024,3),dtype=np.uint8)) for i in range(3)]
def go(i,conf): 
    t=time.time(); r=U.ultralytics_predict(f,im[i],conf,torch.device("cpu"),""); return r,time.time()-t
def fresh(i,conf): U._load.cache_clear(); return go(i,conf)
ok=True
with torch.inference_mode():
    seq=[(0,.0001,False),(1,.0002,False),(2,.0001,True),(0,.0001,False),(0,.3,False)]
    F=[];
    for i,c,hd in seq: opts.data["ad_hd_yolo"]=hd; F.append(fresh(i,c))
    U._load.cache_clear(); R=[]
    for i,c,hd in seq: opts.data["ad_hd_yolo"]=hd; R.append(go(i,c))
for (a,ta),(b,tb) in zip(F,R): print("@@",len(a.bboxes),a.bboxes==b.bboxes and a.confidences==b.confidences,round(ta,3),"->",round(tb,3))
