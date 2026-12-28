import sys,os; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S); import boot,torch
from types import SimpleNamespace as NS
R=boot.R; sys.path.insert(0,R+"/extensions-builtin/sd_forge_spectrum")
from lib_spectrum import SpectrumNode
from modules import processing as P, shared
import importlib.util
sp=importlib.util.spec_from_file_location("spx",R+"/extensions-builtin/sd_forge_spectrum/scripts/spectrum.py"); X=importlib.util.module_from_spec(sp); sp.loader.exec_module(X)
class Mo:
    def clone(s): return s
    def set_model_unet_function_wrapper(s,f): s.f=f
def trace(n,steps):
    m=Mo(); SpectrumNode.patch(m,steps,.25,6,.5,2,0.,6,.9); r=[]
    for i in range(n):
        c=[0]; m.f(lambda x,t,**k:(c.__setitem__(0,1),x*.9)[1],dict(input=torch.randn(2,4,8,8),timestep=torch.full((2,),1000.-i*10),c=dict(transformer_options=dict(cond_or_uncond=[1,0])))); r.append("R" if c[0] else ".")
    return "".join(r)
A=X.SpectrumForForge.actual_steps
t=P.StableDiffusionProcessingTxt2Img(prompt="a",steps=30,denoising_strength=.4,hr_second_pass_steps=10,enable_hr=True); i=P.StableDiffusionProcessingImg2Img(prompt="a",steps=30,denoising_strength=.4)
print("@@ first",A(t),trace(30,30)); t.is_hr_pass=True; print("@@ hires10 old",trace(10,30),"new",A(t),trace(10,A(t)))
t.hr_second_pass_steps=0; print("@@ hires0",A(t)); print("@@ ad old",trace(13,30),"new",A(i),trace(13,A(i)))
try: print("@@ button hr_steps=0 old",trace(30,0))
except Exception as e: print("@@ button hr_steps=0 old ERR",type(e).__name__,e)
print("@@ hires15 old",trace(15,30),"new",trace(15,15))
