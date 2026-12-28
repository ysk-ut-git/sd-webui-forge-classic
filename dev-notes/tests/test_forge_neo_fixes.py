"""Regression tests for forge-neo-fixes.patch (CPU only, no checkpoint needed; the model is mocked).
Run from the root of the Forge Neo repo, inside its venv:  python -m pytest test_forge_neo_fixes.py"""
import os, sys, tempfile
R = os.path.abspath(os.environ.get("FORGE", os.getcwd()))
sys.path.insert(0, R); os.chdir(R)
sys.argv = ["x", "--cpu", "--data-dir", tempfile.mkdtemp()]
from modules import timer, initialize_util, initialize
from modules_forge.initialization import initialize_forge
initialize_forge()
initialize.imports()
import types, os, io, base64, math
import numpy as np, pytest, torch
from PIL import Image
from modules import processing, shared, images, sd_vae, img2img, sd_samplers, sd_samplers_common, rng, sd_models, scripts, sd_schedulers, upscaler_utils
from modules.api import api
from modules_forge import main_entry
from types import SimpleNamespace as NS

class FakeModel:
    is_wan=False; use_distilled_cfg_scale=False; is_sd1=False; tiling_enabled=False
    sd_model_hash="h"
    def __init__(s):
        s.sd_checkpoint_info=NS(name_for_extra="m",short_title="m")
        s.comments=[]; s.extra_generation_params={}
        fo=NS(vae=NS(latent_channels=4)); fo.shallow_copy=lambda: fo
        s.forge_objects=s.forge_objects_original=s.forge_objects_after_applying_lora=fo
        s.model_config=NS(model_type=NS(name="EPS"))
    def set_shift(s,shift): return None

@pytest.fixture
def fake(monkeypatch, tmp_path):
    m=FakeModel()
    monkeypatch.setattr(sd_models.model_data,"sd_model",m)
    for n in ("apply_circular_forge",): monkeypatch.setattr(processing,n,lambda *a,**k:None)
    monkeypatch.setattr(sd_models,"forge_model_reload",lambda *a,**k:None)
    monkeypatch.setattr(processing.sd_unet,"apply_unet",lambda *a,**k:None)
    monkeypatch.setattr(processing,"decode_latent_batch",lambda m,s,**k:[torch.zeros(3,64,64) for _ in range(len(s))])
    monkeypatch.setattr(processing.StableDiffusionProcessing,"setup_conds",lambda s:None)
    monkeypatch.setattr(processing.StableDiffusionProcessingTxt2Img,"sample",lambda s,**k:torch.zeros(len(s.prompts),4,8,8))
    monkeypatch.setitem(shared.opts.data,"live_previews_enable",False)
    monkeypatch.setattr(shared.cmd_opts,"no_prompt_history",True)
    return m

def mk(**k):
    d=dict(prompt="cat",seed=1,subseed=1,width=64,height=64,do_not_save_samples=True,do_not_save_grid=True,sampler_name="Euler",scheduler="Simple",steps=2)
    d.update(k); return processing.StableDiffusionProcessingTxt2Img(**d)

def test_infotext_list_values(fake):
    p=mk(n_iter=2,batch_size=2); p.extra_generation_params["Tag"]=["t0","t1","t2","t3"]
    r=processing.process_images_inner(p)
    assert [t.split("Tag: ")[1].split(",")[0] for t in r.infotexts]==["t0","t1","t2","t3"]

def test_infotext_hr_prompt(fake):
    p=mk(prompt=["a","b"],n_iter=2,batch_size=1)
    p.all_hr_prompts=["ha","hb"]
    p.extra_generation_params["Hires prompt"]=p.get_hr_prompt
    p.prompt=["a","b"]
    r=processing.process_images_inner(p)
    assert "Hires prompt: ha" in r.infotexts[0] and "Hires prompt: hb" in r.infotexts[1]

def test_hr_modules_default(monkeypatch):
    p=mk(enable_hr=True); 
    m=FakeModel(); monkeypatch.setattr(sd_models.model_data,"sd_model",m)
    monkeypatch.setattr(sd_samplers,"create_sampler",lambda *a:None)
    p.firstpass_image=Image.new("RGB",(64,64)); p.latent_scale_mode=None
    monkeypatch.setattr(p,"sample_hr_pass",lambda *a:"done",raising=False)
    assert p.sample(None,None,[1],[1],0,["x"])=="done"

def test_vae_override_survives_and_reports(fake,monkeypatch,tmp_path):
    seen=[]
    fake.first_stage_model=torch.nn.Linear(1,1)
    f=str(tmp_path/"my.safetensors"); from safetensors.torch import save_file
    save_file({"weight":torch.full((1,1),7.),"bias":torch.zeros(1)},f)
    sd_vae.vae_dict["my.safetensors"]=f
    monkeypatch.setattr(processing,"manage_model_and_prompt_cache",lambda p:None)
    orig=fake.first_stage_model.weight.item()
    def inner(p): seen.append((fake.first_stage_model.weight.item(),sd_vae.get_loaded_vae_name())); return 1
    monkeypatch.setattr(processing,"process_images_inner",inner)
    p=mk(); p.override_settings={"sd_vae":"my.safetensors"}  # API: by name
    processing.process_images(p); processing.process_images(p)
    assert seen==[(7.0,"my.safetensors")]*2
    assert fake.first_stage_model.weight.item()==orig and sd_vae.get_loaded_vae_name() is None

def test_vae_automatic(fake,monkeypatch):
    monkeypatch.setattr(processing,"manage_model_and_prompt_cache",lambda p:None)
    monkeypatch.setattr(processing,"process_images_inner",lambda p:1)
    fake.first_stage_model=torch.nn.Linear(1,1)
    p=mk(); p.override_settings={"sd_vae":"Automatic"}
    processing.process_images(p)

def test_vae_restore_other_model(fake,monkeypatch,tmp_path):
    from safetensors.torch import save_file
    fake.first_stage_model=torch.nn.Linear(1,1)
    f=str(tmp_path/"v.safetensors"); save_file({"weight":torch.full((1,1),7.),"bias":torch.zeros(1)},f)
    sd_vae.reload_vae_weights(f)
    other=FakeModel(); other.first_stage_model=torch.nn.Linear(1,1); w=other.first_stage_model.weight.item()
    monkeypatch.setattr(sd_models.model_data,"sd_model",other)
    sd_vae.restore_vae_weights()
    assert other.first_stage_model.weight.item()==w and sd_vae.base_vae is None

def test_styles_file():
    import importlib.util
    s=importlib.util.spec_from_file_location("pff","scripts/prompts_from_file.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
    assert m.cmdargs('--prompt a --styles "foo, bar"')["styles"]==["foo","bar"]

def test_seed_iter(monkeypatch):
    import importlib.util
    s=importlib.util.spec_from_file_location("pff","scripts/prompts_from_file.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
    got=[]
    def pi(p): got.append(p.seed); return NS(images=[],all_prompts=[],all_negative_prompts=[],all_seeds=[],all_subseeds=[],infotexts=[])
    monkeypatch.setattr(m,"process_images",pi)
    p=mk(seed=10); sc=m.PromptsFromTexts()
    sc.run(p,True,False,"start","--prompt a --batch_size 3\n--prompt b")
    assert got==[10,13]

def test_batch_styles_restored(monkeypatch,tmp_path):
    Image.new("RGB",(64,64)).save(tmp_path/"a.png")
    p=processing.StableDiffusionProcessingImg2Img(prompt="x",seed=1,sampler_name="Euler",steps=2,override_settings={})
    monkeypatch.setattr(scripts,"scripts_img2img",NS(run=lambda *a:NS(images=[],infotexts=[])))
    before=shared.opts.infotext_styles
    try:
        img2img.process_batch(p,str(tmp_path),"","",(),use_png_info=True,png_info_props=["Prompt"])
        assert shared.opts.infotext_styles==before
    finally: shared.opts.infotext_styles=before

def test_batch_ckpt_override(monkeypatch,tmp_path):
    Image.new("RGB",(64,64)).save(tmp_path/"a.png"); seen=[]
    monkeypatch.setattr(img2img,"get_closet_checkpoint_match",lambda n: NS(name="full/ck.safetensors") if n else None)
    p=processing.StableDiffusionProcessingImg2Img(prompt="x",seed=1,sampler_name="Euler",steps=2,override_settings={"sd_model_checkpoint":"ck"})
    monkeypatch.setattr(scripts,"scripts_img2img",NS(run=lambda p,*a:(seen.append(p.override_settings["sd_model_checkpoint"]),NS(images=[],infotexts=[]))[1]))
    before=shared.opts.infotext_styles
    try: img2img.process_batch(p,str(tmp_path),"","",(),use_png_info=True,png_info_props=[])
    finally: shared.opts.infotext_styles=before
    assert seen==["full/ck.safetensors"]

@pytest.mark.parametrize("name",["猫"*120,"a"*240])
def test_long_name(tmp_path,name):
    d=tmp_path/("d"*100)/("e"*100); im=Image.new("RGB",(8,8))
    fn,_=images.save_image(im,str(d),"",extension="png",forced_filename=name,save_to_dirs=False)
    assert os.path.dirname(fn)==str(d) and os.path.exists(fn) and len(os.path.basename(fn).encode())<=255
    assert os.path.basename(fn).startswith(name[:50])

@pytest.mark.parametrize("size",[(300,200),(40,500),(64,64),(512,512),(700,300),(1200,900)])
def test_grid_roundtrip(size):
    a=np.full((size[1],size[0],3),200,np.uint8); im=Image.fromarray(a)
    out=np.asarray(images.combine_grid(images.split_grid(im,512,512,64)))
    assert out.shape==a.shape and out.min()>=199

@pytest.mark.parametrize("fmt",["png","jpg","webp","avif","jxl","heif"])
def test_api_formats(monkeypatch,fmt):
    from modules import images as I
    monkeypatch.setitem(shared.opts.data,"samples_format",fmt)
    im=Image.new("RGB",(64,64),"red"); im.info["parameters"]="cat 猫\nSteps: 2"
    d=base64.b64decode(api.encode_pil_to_base64(im)); o=Image.open(io.BytesIO(d))
    info,_=images.read_info_from_image(o); assert info=="cat 猫\nSteps: 2"

@pytest.mark.parametrize("url,ok",[("http://127.0.0.1/x",False),("http://127.0.0.1:80/x",False),("http://8.8.8.8:8080/x",True),("http://8.8.8.8/x",True),("http://[::1]/x",False)])
def test_verify_url(url,ok): assert api.verify_url(url) is ok

def test_seed_resize_16x(monkeypatch):
    monkeypatch.setattr(processing,"opt_f",16)
    g=rng.ImageRNG((4,32,32),[1],seed_resize_from_h=512,seed_resize_from_w=512)
    a=g.next(); b=rng.ImageRNG((4,32,32),[1]).next(); assert torch.equal(a,b)
def test_seed_resize_5d():
    rng.ImageRNG((4,1,32,32),[1],seed_resize_from_h=128,seed_resize_from_w=128).next()

def test_tiles():
    calls=[]
    class M(torch.nn.Module):
        def __init__(s): super().__init__(); s.architecture=NS(name="x")
        def forward(s,x): calls.append(x.shape); return x.repeat_interleave(2,2).repeat_interleave(2,3)
    x=torch.rand(1,3,1408,1408)   # 3 exact tiles of 512/64
    o=upscaler_utils.upscale_tensor_tiles(M(),x,512,64,"t")
    assert torch.allclose(o,x.repeat_interleave(2,2).repeat_interleave(2,3),atol=1e-3)
    assert len(calls)==9

def test_tiles_cpu_interrupt(monkeypatch):
    monkeypatch.setattr(shared.state,"interrupted",True)
    im=Image.new("RGB",(600,600)); assert upscaler_utils.upscale_with_model_cpu(None,im,tile_size=512,tile_overlap=64).size

@pytest.mark.parametrize("f",["PredictionFlux","PredictionDiscreteFlow"])
def test_ztsnr_flow(fake,monkeypatch,f):
    from backend.modules import k_prediction as K
    fake.forge_objects.unet=NS(model=NS(predictor=getattr(K,f)(NS(sampling_settings={}))))
    monkeypatch.setitem(shared.opts.data,"sd_noise_schedule","Zero Terminal SNR")
    r=processing.process_images_inner(mk()); assert "Zero Terminal" not in r.infotexts[0]

def test_ckpt_sibling(monkeypatch,tmp_path):
    a=tmp_path/"ckpt"; b=tmp_path/"ckpt-xl"; a.mkdir(); b.mkdir(); (b/"m.ckpt").write_bytes(b"0"*100)
    monkeypatch.setattr(sd_models.cmd_opts,"ckpt_dirs",[str(a),str(b)])
    assert sd_models.CheckpointInfo(str(b/"m.ckpt")).name=="m.ckpt"

def test_second_order_flags():
    import k_diffusion.sampling as S
    bad=[]
    for x in sd_samplers.all_samplers:
        n=[0]
    for label,fn in (("DPM++ 2s a RF","sample_dpmpp_2s_ancestral_RF"),("Kohaku LoNyu Yog","sample_Kohaku_LoNyu_Yog"),("Heun","sample_heun"),("Euler","sample_euler"),("DPM++ 2M","sample_dpmpp_2m"),("ER SDE","sample_er_sde"),("LCM","sample_lcm"),("Res Multistep","sample_res_multistep")):
        c=[0]
        class W:
            inner_model=NS(inner_model=NS(forge_objects=NS(unet=NS(model=NS(predictor=None)))),predictor=None)
            def __call__(s,x,sig,**k): c[0]+=1; return x*0.5
        try: getattr(S,fn)(W(),torch.randn(1,4,8,8),torch.linspace(0.99,0,21),disable=True)
        except Exception as e: print(label,repr(e)); continue
        cfg=sd_samplers.find_sampler_config(label); print(label,c[0],cfg and cfg.total_steps(20))
        if cfg and abs(c[0]-cfg.total_steps(20))>2: bad.append((label,c[0],cfg.total_steps(20)))
    assert bad==[]

def test_prompt_overrun():
    from modules.prompt_parser import reconstruct_cond_batch as r, ScheduledPromptConditioning as C
    c=[[C(5,torch.tensor([0.])),C(10,torch.tensor([1.]))]]
    assert [r(c,i).item() for i in (0,5,6,10,11,25)]==[0,0,1,1,1,1]

def test_xyz_alias():
    import importlib.util
    s=importlib.util.spec_from_file_location("xyz","scripts/xyz_grid.py"); m=importlib.util.module_from_spec(s)
    try: s.loader.exec_module(m)
    except Exception as e: pytest.skip(repr(e))
    p=mk(); o=[a for a in m.axis_options if a.label=="Sampler"][0]; o.confirm(p,["k_euler_a"]); o.apply(p,"k_euler_a",[]); assert p.sampler_name=="Euler a"

@pytest.mark.parametrize("fmt",["avif","jxl","heif","webp"])
def test_save_formats(tmp_path,fmt):
    fn,_=images.save_image(Image.new("RGB",(64,64)),str(tmp_path),"",extension=fmt,info="cat\nSteps: 2",forced_filename="x")
    assert images.read_info_from_image(Image.open(fn))[0]=="cat\nSteps: 2"

def test_redirect_blocked(monkeypatch):
    monkeypatch.setitem(shared.opts.data,"api_enable_requests",True); monkeypatch.setitem(shared.opts.data,"api_forbid_local_requests",True)
    urls=[]
    def get(u,**k):
        urls.append((u,k.get("allow_redirects",True))); return NS(is_redirect=True,headers={"location":"http://127.0.0.1/s"},content=b"")
    monkeypatch.setattr(api.requests,"get",get)
    with pytest.raises(Exception) as e: api.decode_base64_to_image("http://8.8.8.8/a.png")
    assert urls==[("http://8.8.8.8/a.png",False)] and "local resource" in str(e.value.detail)
import importlib.util
def load(n):
    s=importlib.util.spec_from_file_location(n,f"scripts/{n}.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

@pytest.mark.parametrize("precise",[False,True])
def test_scaled_mask_batch(fake,monkeypatch,precise):
    monkeypatch.setitem(shared.opts.data,"img2img_inpaint_precise_mask",precise)
    monkeypatch.setattr(sd_samplers,"create_sampler",lambda *a:None)
    monkeypatch.setattr(processing,"images_tensor_to_samples",lambda im,*a:torch.zeros(len(im),4,8,8))
    monkeypatch.setattr(processing.StableDiffusionProcessingImg2Img,"img2img_image_conditioning",lambda *a:None)
    m=Image.new("L",(128,128)); m.paste(255,(32,32,96,96))
    def run(bs):
        p=processing.StableDiffusionProcessingImg2Img(prompt="x",sampler_name="Euler",width=64,height=64,mask=m,mask_blur=0,inpainting_fill=1,batch_size=bs)
        p.init_images=[Image.new("RGB",(256,256),"red")]*bs; p.init(["x"]*bs,[1]*bs,[1]*bs); return p
    a,b=run(1),run(3)
    assert b.paste_to==a.paste_to
    if precise: assert [o[1].shape for o in b.overlay_images]==[(256,256)]*3

def test_batch_state_leak(monkeypatch,tmp_path):
    for n in "ab": Image.new("RGB",(64,64)).save(tmp_path/f"{n}.png")
    p=processing.StableDiffusionProcessingImg2Img(prompt="x",seed=1,sampler_name="Euler",override_settings={})
    seen=[]
    def run(p,*a): seen.append((p.inpaint_full_res,p.mask,p.paste_to)); p.inpaint_full_res=False; p.mask="stale"; p.paste_to=(1,2,3,4); return NS(images=[],infotexts=[])
    monkeypatch.setattr(scripts,"scripts_img2img",NS(run=run))
    img2img.process_batch(p,str(tmp_path),"","",()); assert seen==[(True,None,None)]*2

def test_loopback(monkeypatch):
    m=load("loopback"); saved=[]
    monkeypatch.setattr(m.processing,"process_images",lambda p:NS(seed=p.seed,info="INFO",images=[Image.new("RGB",(64,64))]))
    monkeypatch.setattr(m.images,"save_image",lambda *a,**k:saved.append(k["info"])); monkeypatch.setattr(m,"Processed",lambda *a:a)
    p=processing.StableDiffusionProcessingImg2Img(prompt="x",seed=1,sampler_name="Euler",n_iter=1); p.init_images=[Image.new("RGB",(64,64))]; p.extra_generation_params={"Keep":"1"}
    monkeypatch.setitem(shared.opts.data,"grid_save",True)
    [v for v in vars(m).values() if isinstance(v,type) and issubclass(v,scripts.Script) and v is not scripts.Script][0]().run(p,2,0.5,"Linear"); assert saved==["INFO"] and p.extra_generation_params["Keep"]=="1"

REAL_SAMPLE=processing.StableDiffusionProcessingTxt2Img.sample
def test_interrupt_skips_hr(monkeypatch):
    m=FakeModel(); monkeypatch.setattr(sd_models.model_data,"sd_model",m); calls=[]
    lat=torch.zeros(1,4,8,8)
    monkeypatch.setattr(sd_samplers,"create_sampler",lambda *a:NS(sample=lambda *a,**k:lat))
    monkeypatch.setattr(processing,"apply_token_merging",lambda *a:None)
    monkeypatch.setattr(processing,"decode_latent_batch",lambda *a,**k:(calls.append(1),[torch.zeros(3,8,8)])[1])
    monkeypatch.setattr(sd_models,"forge_model_reload",lambda:calls.append(2))
    p=mk(enable_hr=True); p.latent_scale_mode=None; p.rng=NS(next=lambda:lat)
    monkeypatch.setattr(p,"txt2img_image_conditioning",lambda x:None,raising=False)
    monkeypatch.setattr(shared.state,"interrupted",True)
    assert p.sample(None,None,[1],[1],0,["x"]) is lat and calls==[]


# Python 3.14
def test_shared_properties_are_not_shadowed(monkeypatch):
    model=object(); monkeypatch.setattr(sd_models.model_data,"sd_model",model)
    monkeypatch.setitem(shared.opts.data,"batch_cond_uncond",False)
    def read(): return shared.sd_model, shared.batch_cond_uncond
    assert all(read()==(model,False) for _ in range(100))   # wrong from the 2nd read, when shadowed

def test_gradio_schema_bool():
    import modules.gradio_extensions, gradio_client.utils as U
    assert U.json_schema_to_python_type({"type":"object","additionalProperties":True})=="Dict(str, Any)"

@pytest.mark.parametrize("line,met",[('pip==0.1;python_version<"3.0"',True),('nope==1;python_version<"3.0"',True),('nope==1;python_version>="3.0"',False),('nope==1',False)])
def test_requirements_marker(tmp_path,line,met):
    from modules import launch_utils
    f=tmp_path/"r.txt"; f.write_text("numpy==1.0\n"+line+"\n"); assert launch_utils.requirements_met(str(f)) is met

# --- load / sampling / output pipeline ---
def test_ignore_start_is_one_prefix(capsys):
    from backend.state_dict import load_state_dict
    m=torch.nn.ModuleDict({k:torch.nn.Linear(1,1,bias=False) for k in ("model","lm_head","other")})
    load_state_dict(m,{"other.weight":torch.ones(1,1)},ignore_start="lm_head.")
    s=capsys.readouterr().out; assert "model.weight" in s and "lm_head" not in s
    load_state_dict(m,{"other.weight":torch.ones(1,1)},ignore_start=["lm_head","model"]); assert "Missing" not in capsys.readouterr().out

def _sampler():
    s=sd_samplers_common.Sampler("x"); s.model_wrap_cfg=NS(); s.config=sd_samplers_common.SamplerData("x",None,[],{}); return s

@pytest.mark.parametrize("exc",[sd_samplers_common.InterruptedException,RecursionError])
def test_interrupt_before_first_step(exc):
    s=_sampler(); s.initial_latent=x=torch.ones(1,4,8,8); shared.state.current_latent=torch.zeros(1,4,2,2)  # left by the previous pass
    def stop(): raise exc
    assert s.launch_sampling(3,stop) is x
    y=torch.zeros(1,4,8,8)
    def later(): sd_samplers_common.store_latent(y); raise exc
    assert s.launch_sampling(3,later) is y

@pytest.mark.parametrize("src",["CPU","NV"])
def test_mask_noise_follows_seed(src,monkeypatch):
    monkeypatch.setitem(shared.opts.data,"randn_source",src); r=[]
    for _ in range(2): rng.ImageRNG((4,8,8),[5]).next(); r.append(torch.randn_like(torch.zeros(4)))
    assert torch.equal(*r)

@pytest.mark.parametrize("skip,expected",[(0.,[7]*4),(.25,[1,7,7,7]),(.5,[1,1,7,7]),(1.,[1]*4)])
def test_skip_early_cond(skip,expected,monkeypatch):
    from modules import sd_samplers_cfg_denoiser as D
    got=[]; monkeypatch.setattr(D,"sampling_function",lambda s,**k:(got.append(k["cond_scale"]),(torch.zeros(1,4,2,2),)*3)[1])
    monkeypatch.setattr(D.prompt_parser,"reconstruct_multicond_batch",lambda c,i:([],c)); monkeypatch.setattr(D.prompt_parser,"reconstruct_cond_batch",lambda c,i:c)
    monkeypatch.setattr(D.sd_samplers_common,"apply_refiner",lambda *a:False); monkeypatch.setitem(shared.opts.data,"skip_early_cond",skip)
    monkeypatch.setattr(shared.state,"interrupted",False); monkeypatch.setattr(shared.state,"skipped",False)
    d=D.CFGDenoiser(NS()); d.p=NS(is_hr_pass=False,extra_generation_params={},scripts=None); d.total_steps=4; x=torch.zeros(1,4,2,2)
    for _ in range(4): d(x,torch.ones(1),x,x,7,0.,None)
    assert got==expected

def test_replaced_with_older_file(tmp_path):
    from modules import hashes, cache
    f=tmp_path/"a.bin"; f.write_bytes(b"new"); a=hashes.sha256(str(f),"t/a"); v=cache.cached_data_for_file("t","a",str(f),lambda:"new")
    f.write_bytes(b"old"); os.utime(f,(1e9,1e9))
    assert hashes.sha256(str(f),"t/a")!=a and cache.cached_data_for_file("t","a",str(f),lambda:"old")=="old"!=v

def test_vae_clone_keeps_everything():
    from backend.patcher.vae import VAE
    v=VAE(no_init=True)
    names="output_channels memory_used_encode memory_used_decode upscale_ratio downscale_ratio upscale_index_formula downscale_index_formula latent_dim latent_channels first_stage_model device vae_dtype output_device is_wan".split()
    for n in names: setattr(v,n,object())
    v.patcher=NS(clone=lambda:"p"); c=v.clone(); assert all(getattr(c,n) is getattr(v,n) for n in names)

def test_vae_posterior_is_reproducible():
    from backend.nn.vae import DiagonalGaussianDistribution as G
    z=torch.zeros(1,8,4,4); torch.manual_seed(1); s=torch.get_rng_state(); a=G(z).sample(); assert torch.equal(s,torch.get_rng_state())
    torch.manual_seed(2); assert torch.equal(a,G(z).sample()) and a.std()>.5

def test_png_output(tmp_path):
    im=Image.fromarray(np.random.default_rng(0).integers(0,255,(64,64,3),dtype=np.uint8)); f=str(tmp_path/"a.png")
    images.save_image_with_geninfo(im,None,f); r=Image.open(f); assert "parameters" not in r.info and np.array_equal(np.asarray(r),np.asarray(im))
    images.save_image_with_geninfo(im,"info",f); assert Image.open(f).info["parameters"]=="info"

def test_key_seed_is_crc32():
    from backend.patcher.lora import string_to_seed
    assert string_to_seed("123456789")==0xCBF43926  # standard check value; the seed must not change

def test_sampling_prepare_does_not_accumulate(monkeypatch):
    from backend.sampling import sampling_function as F
    monkeypatch.setattr(F.memory_management,"load_models_gpu",lambda **k:None); c=NS(inference_memory_requirements=lambda d:0,get_models=lambda:["c"])
    u=NS(memory_required=lambda s:0,extra_preserved_memory_during_sampling=0,extra_model_patchers_during_sampling=["e"],controlnet_linked_list=c,model_dtype=lambda:None,has_online_lora=lambda:False,model=None,list_controlnets=lambda:[])
    for _ in range(2): F.sampling_prepare(u,torch.zeros(1,4,8,8))
    assert u.extra_model_patchers_during_sampling==["e"]
