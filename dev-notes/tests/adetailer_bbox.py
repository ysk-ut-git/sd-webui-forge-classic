"""Each region must be inpainted with its own bbox (aspect ratio, dynamic denoising).
AD=/path/adetailer-neo python dev-notes/tests/adetailer_bbox.py   # exits with 1 on a mismatch"""
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adetailer_sim.py")).read().split("A.get_models=None")[0])
import numpy as np
shared.opts.data.update(ad_match_inpaint_bbox_size="Strict", ad_dynamic_denoise_power=1)
SEEN=[]; fix=A.AfterDetailerScript.fix_p2
def spy(self,p,p2,pp,args,pred,j):
    m=p2.image_mask; fix(self,p,p2,pp,args,pred,j); SEEN.append((m.getbbox(),p2.width,p2.height,round(p2.denoising_strength,4)))
A.AfterDetailerScript.fix_p2=spy
W,H=1024,1024; bad=0
def want(b,dyn=True):  # b: bbox of the region
    w,h=b[2]-b[0],b[3]-b[1]; r=(1024*1024*w/h)**.5; return (round(r/64)*64,round(r*h/w/64)*64,round(.4*(1-w*h/W/H if dyn else 1),4))
def check(name,got,exp):
    global bad; ok=got==exp; bad+=not ok; print("OK  " if ok else "FAIL",name,"| got",got,"| expected",exp)
SMALL,WIDE,TALL=[20,20,30,60],[300,60,700,200],[60,300,200,900]
def case(name,boxes,exp,**ad):
    BOX[:]=boxes; SEEN.clear()
    try: _run(name,nface=len(boxes),**ad); got=[s[1:] for s in SEEN]
    except Exception as e: got=type(e).__name__
    check(name,got,exp)
case("no filter",[SMALL,WIDE,TALL],[want(SMALL),want(WIDE),want(TALL)],ad_dilate_erode=0)
case("erosion removes the 1st",[SMALL,WIDE,TALL],[want(WIDE),want(TALL)],ad_dilate_erode=-24)
case("erosion removes the middle",[WIDE,SMALL,TALL],[want(WIDE),want(TALL)],ad_dilate_erode=-24)
case("erosion removes all",[SMALL],[],ad_dilate_erode=-24)
case("merge",[WIDE,TALL],[want([60,60,700,900])],ad_mask_merge_invert="Merge")
case("merge, 1 region",[WIDE],[want(WIDE)],ad_mask_merge_invert="Merge")
case("merge after erosion",[SMALL,WIDE,TALL],[want([60,60,700,900])],ad_mask_merge_invert="Merge",ad_dilate_erode=-24)
case("invert",[WIDE],[want([0,0,W,H],False)],ad_mask_merge_invert="Merge and Invert")
shared.opts.data["ad_dynamic_denoise_power"]=-1
case("invert, negative power",[WIDE],[want([0,0,W,H],False)],ad_mask_merge_invert="Merge and Invert")
shared.opts.data["ad_dynamic_denoise_power"]=1
case("invert, nothing left",[[0,0,W,H]],[],ad_mask_merge_invert="Merge and Invert")
# img2img "Only masked": the user's mask only covers TALL
s=A.AfterDetailerScript(); A.is_img2img_inpaint=A.is_inpaint_only_masked=lambda p:True
um=Image.new("L",(W,H)); um.paste(255,(100,600,150,700)); s.get_image_mask=lambda p:um
BOX[:]=[WIDE,TALL]; faces=2; p_=pred(image=Image.new("RGB",(W,H))); args=A.ADetailerArgs(ad_model="face_yolov8n.pt",ad_dilate_erode=0)
ms=s.pred_preprocessing(None,p_,args); check("img2img mask",[list(b) for b in p_.bboxes],[TALL]); check("img2img mask (masks)",[m.getbbox() for m in ms],[(60,300,201,901)])
# every option at once must keep the pairs together
rng=np.random.default_rng(0); n=0; order=shared.opts.data.get("ad_bbox_sortby")
for t in range(200):
    faces=int(rng.integers(1,7)); BOX[:]=[[int(x),int(y),int(x+w),int(y+h)] for x,y,w,h in zip(rng.integers(0,600,faces),rng.integers(0,600,faces),rng.integers(5,300,faces),rng.integers(5,300,faces))]
    shared.opts.data["ad_bbox_sortby"]=A.BBOX_SORTBY[t%len(A.BBOX_SORTBY)]
    q=pred(image=Image.new("RGB",(W,H))); a=A.ADetailerArgs(ad_model="face_yolov8n.pt",ad_dilate_erode=-20,ad_mask_k=int(rng.integers(0,4)),ad_mask_min_ratio=float(rng.choice([0,.01])))
    ms=s.pred_preprocessing(None,q,a); n+=len(ms)!=len(q.bboxes) or any(not(b[0]<=m.getbbox()[0] and b[1]<=m.getbbox()[1] and b[2]+1>=m.getbbox()[2] and b[3]+1>=m.getbbox()[3] and abs((b[2]-b[0])-(m.getbbox()[2]-m.getbbox()[0]))<=22) for m,b in zip(ms,q.bboxes))
check("200 random combinations, mismatches",n,0)
print("failures:",bad); sys.exit(bad>0)
