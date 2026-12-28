import os,sys; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S)
NEO="lllyasviel" not in os.environ.get("FORGE","")
AD=os.environ["AD"]
import boot, torch, collections, importlib.util
from types import SimpleNamespace as NS
from PIL import Image, ImageDraw
from modules import processing as P, shared, sd_models, sd_samplers, scripts, extra_networks, sd_samplers_common
sys.path.insert(0,AD); sys.path.insert(0,AD+"/scripts")
C=collections.Counter(); LOG=[]
import torch as T
from backend.diffusion_engine import sdxl
from backend.nn.unet import Timestep
from backend import memory_management
memory_management.load_model_gpu=lambda *a:C.update(['TE読込'])
class M:
    is_wan=False;use_distilled_cfg_scale=False;is_sd1=False;is_sdxl=False;is_inpaint=False;tiling_enabled=False;sd_model_hash="h";cond_stage_key="";use_shift=False;ini_latent=None
    sd_checkpoint_info=NS(name_for_extra="m",short_title="m",name="m"); comments=[];extra_generation_params={}
    model_config=NS(model_type=NS(name="EPS"),ztsnr=False)
    def __init__(s):
        fo=NS(vae=NS(latent_channels=4)); fo.shallow_copy=lambda:fo
        s.forge_objects=s.forge_objects_original=s.forge_objects_after_applying_lora=fo
    def set_shift(s,shift):return None
    def set_clip_skip(s,*a):pass
    def get_learned_conditioning(s,t): C["テキスト符号化"]+=1; return torch.zeros(len(t),2,2)

class StableDiffusionXL(sdxl.StableDiffusionXL):
    __init__=lambda s:None
def enc(d,pool):
    def f(t):
        C['テキスト符号化']+=1
        o=T.stack([T.full((77,d),float(sum(map(ord,x))%97)/97) for x in t]); return (o,o[:,0,:1280]*2) if pool else o
    return f
class StableDiffusion(M): pass
class Unknown(M): pass
if os.environ.get("MODEL","xl")=="xl":
    m=StableDiffusionXL()
    for k,v in list(vars(M).items()):
        if k[:2]!="__" and k!="get_learned_conditioning": setattr(StableDiffusionXL,k,v)
    M.__init__(m); m.is_sdxl=True; m.forge_objects.clip=NS(patcher=None); m.text_processing_engine_l=enc(768,False); m.text_processing_engine_g=enc(1280,True); m.embedder=Timestep(256)
else: m=(StableDiffusion if os.environ["MODEL"]=="sd15" else Unknown)()
sd_models.model_data.sd_model=m
PROG=[]
def sig(c):
    if c is None: return 0.
    ss=[x for q in c.batch for y in q for x in y.schedules] if hasattr(c,"batch") else [x for q in c for x in q]
    v=0.
    for x in ss:
        d=x.cond if isinstance(x.cond,dict) else {"c":x.cond}
        for k in sorted(d): t=d[k].double().flatten(); v+=float((t*T.arange(1,len(t)+1)).sum())+x.end_at_step
    return v%1000/1000
class Samp:
    def step(s,n):
        st=shared.state; st.sampling_steps=n
        for i in (0,n//2,n):
            st.sampling_step=i
            if st.job_count>0: PROG.append((min(1,st.job_no/st.job_count+i/n/st.job_count),st.textinfo))
    def out(s,x,noise,c,uc): return T.tanh(x*.3+noise*.2+sig(c)-sig(uc)*.5)
    def sample(s,p,x,c,uc,*a,**k): C["1回目"]+=1; s.step(p.steps); return s.out(x*0,x,c,uc)
    def sample_img2img(s,p,x,noise,c,uc,*a,steps=None,**k):
        n=sd_samplers_common.setup_img2img_steps(p,steps)[1]+1; kind="ADetailer" if getattr(p,"_ad_inner",False) else "Hires"
        C[kind]+=1; WORK[kind]+=n*x.shape[-1]*x.shape[-2]*64/1024/1024; SZ.append((x.shape[-1]*8,x.shape[-2]*8)); s.step(n); return s.out(x,noise,c,uc)
WORK=collections.Counter(); SZ=[]
sd_samplers.create_sampler=lambda *a:Samp()
P.apply_token_merging=lambda *a:None
if hasattr(P,"apply_circular_forge"): P.apply_circular_forge=lambda *a:None
P.sd_unet.apply_unet=lambda *a:None
P.manage_model_and_prompt_cache=lambda p:setattr(p,"_x",1)
for n in ("forge_model_reload",):
    f=lambda *a,**k:(m,False); setattr(sd_models,n,f); setattr(P,n,f)
P.decode_latent_batch=lambda mdl,s,**k:P.DecodedSamples([T.nn.functional.interpolate(q[None,:3],scale_factor=8)[0] for q in s])
P.images_tensor_to_samples=lambda im,*a:T.cat([T.nn.functional.avg_pool2d(im,8)]*2,1)[:,:4]
for c in (P.StableDiffusionProcessing,P.StableDiffusionProcessingTxt2Img): c.txt2img_image_conditioning=lambda s,*a,**k:None; c.img2img_image_conditioning=lambda s,*a,**k:None
extra_networks.extra_network_registry.clear()
shared.opts.data["live_previews_enable"]=False; shared.cmd_opts.no_prompt_history=True; shared.cmd_opts.ad_no_huggingface=True
if NEO:
    import lib_adetailer; lib_adetailer.get_models=lambda *a,**k:{"face_yolov8n.pt":"x"}; f=AD+"/scripts/adetailer.py"
else:
    import adetailer; adetailer.get_models=lambda *a,**k:{"face_yolov8n.pt":"x"}; f=AD+"/scripts/!adetailer.py"
sp=importlib.util.spec_from_file_location("ad_script",f); A=importlib.util.module_from_spec(sp); sys.modules["ad_script"]=A; sp.loader.exec_module(A)
faces=1
BOX=[[40,40,140,170],[300,60,380,200],[60,300,460,480]]
def pred(*a,image=None,**k):
    w,h=image.size; ms=[];bb=[]
    for i in range(faces):
        b=BOX[i]; mk=Image.new("L",(w,h)); ImageDraw.Draw(mk).rectangle(b,fill=255); ms.append(mk); bb.append(b)
    return A.PredictOutput(bboxes=bb,masks=ms,confidences=[0.9]*faces,preview=image)
A.ultralytics_predict=pred
class Hook(scripts.Script):
    def title(s): return "hook"
    def show(s,i): return scripts.AlwaysVisible
    def process_before_every_sampling(s,p,*a,**k): C["フック:"+("ADetailer" if getattr(p,"_ad_inner",False) else "Hires" if getattr(p,"is_hr_pass",False) else "1回目")]+=1

import hashlib,json
RES={}
_n=[0]
def run(name,*a,**k):
    _n[0]+=1
    part,of=map(int,os.environ.get('PART','0/1').split('/'))
    if _n[0]%of==part: return _run(name,*a,**k)
def _run(name,nface=3,n_iter=1,bs=1,hr=True,tabs=1,opt={},upscale=False,prompt="cat",main_kw={},**ad):
    global faces; faces=nface; C.clear(); PROG.clear(); WORK.clear(); SZ.clear(); shared.state.begin(job=name)
    P.StableDiffusionProcessing.cached_c=[None]*3; P.StableDiffusionProcessing.cached_uc=[None]*3
    old=dict(shared.opts.data); shared.opts.data.update(opt)
    kw=dict(prompt=prompt,negative_prompt="bad",seed=1,subseed=1,width=512,height=512,n_iter=n_iter,batch_size=bs,steps=30,cfg_scale=7,hr_cfg=7,sampler_name="Euler",scheduler="Simple",enable_hr=hr,hr_upscaler="Latent",hr_scale=2,hr_second_pass_steps=10,denoising_strength=0.4,do_not_save_samples=True,do_not_save_grid=True,override_settings={},hr_additional_modules=["Use same choices"]); kw.update(main_kw)
    p=P.StableDiffusionProcessingTxt2Img(**kw)
    if upscale: p.txt2img_upscale=True; p.firstpass_image=Image.new("RGB",(512,512))
    r=scripts.ScriptRunner(); s=A.AfterDetailerScript()
    d=dict(ad_model="face_yolov8n.pt",ad_tab_enable=True,ad_denoising_strength=0.4); d.update(ad); a=[True,False]+[dict(d) for _ in range(tabs)]
    s.args_from,s.args_to=0,len(a); s.filename="/x/adetailer.py"; s.is_txt2img=True; s.is_img2img=False; s.alwayson=True; s.name="adetailer"
    r.scripts=r.alwayson_scripts=[s]; p.scripts=r; p.script_args=a
    out=P.process_images(p); pr=[x[0] for x in PROG]
    h=hashlib.md5(b"".join(i.tobytes() for i in out.images)).hexdigest()[:10]
    RES[name]=dict(img=h,infotext=hashlib.md5("".join(out.infotexts).encode()).hexdigest()[:8],te=C["テキスト符号化"],teload=C["TE読込"],inner=C["ADetailer"],hires=C["Hires"],back=sum(y<x-1e-9 for x,y in zip(pr,pr[1:])),end=round(pr[-1],3),work={k:round(v,1) for k,v in WORK.items()},sizes=list(SZ),texts=sorted({str(t) for _,t in PROG}),job=(shared.state.job_no,shared.state.job_count))
    shared.opts.data.clear(); shared.opts.data.update(old); return RES[name]
A.get_models=None
A.opts.data["ad_match_inpaint_bbox_size"]="Strict"
run("hires 3face"); run("no hires",hr=False); run("2tabs",tabs=2); run("count3",n_iter=3); run("size2 2tabs",bs=2,tabs=2); run("button",upscale=True); run("0face",nface=1,ad_confidence=0.3)
run("own prompt",ad_prompt="[PROMPT], face[SEP]eye[SEP][SKIP]"); run("AND/schedule",prompt="a AND b [x:y:0.5]:0.7"); run("neg own",ad_negative_prompt="ugly"); run("own steps",ad_use_steps=True,ad_steps=12)
run("fixed size",ad_use_inpaint_width_height=True); run("nocache",opt=dict(persistent_cond_cache=False)); run("cfg1",main_kw=dict(cfg_scale=1,hr_cfg=1)); run("clipskip+crop",opt=dict(CLIP_stop_at_last_layers=2,sdxl_crop_top=8))
if "base" not in AD:
    run("cap0.5",opt=dict(ad_max_megapixels=0.5)); run("skip1",opt=dict(ad_skip_large_region=1.2),BOXX=None) if 0 else None
    BOX[2]=[20,20,1000,1000]; run("bigface off"); run("bigface skip1",opt=dict(ad_skip_large_region=1.2)); run("bigface cap+skip",opt=dict(ad_skip_large_region=1.2,ad_max_megapixels=0.5))
print("@@"+json.dumps(RES))
