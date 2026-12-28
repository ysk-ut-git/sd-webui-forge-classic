"""Run load -> sampling -> VAE -> save on CPU with a real checkpoint file (see make_random_checkpoint.py).
CK=random.safetensors python dev-notes/tests/pipeline.py profile   # seconds per stage
CK=random.safetensors python dev-notes/tests/pipeline.py images    # image hashes; run with FORGE=/other/copy and diff the output
Use the same OMP_NUM_THREADS for both runs: the thread count alone changes the hashes."""
import collections, functools, hashlib, os, sys, tempfile, time
mode, ck, W = sys.argv[1], os.path.abspath(os.environ["CK"]), int(os.environ.get("W", 128))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boot
import numpy as np
from PIL import Image
from modules import hashes, images, modelloader, processing, prompt_parser, sd_models, sd_samplers_cfg_denoiser, shared
import backend.loader, backend.memory_management
from backend.patcher.vae import VAE

T, N = collections.Counter(), collections.Counter()
def timed(owner, name, label=None):
    f, label = getattr(owner, name), label or name
    @functools.wraps(f)
    def g(*a, **k):
        t = time.perf_counter()
        try: return f(*a, **k)
        finally: T[label] += time.perf_counter() - t; N[label] += 1
    setattr(owner, name, g)

def report(title, total):
    print(f"{title}: {total:.3f}s"); [print(f"  {k:<36} n={N[k]:<3} {v:.3f}s") for k, v in T.items()]; T.clear(); N.clear()

if mode == "profile":
    timed(hashes, "calculate_sha256"); timed(backend.loader, "split_state_dict"); timed(backend.loader, "load_huggingface_component")
modelloader.load_upscalers()
info = sd_models.CheckpointInfo(ck); info.register(); shared.opts.data["sd_model_checkpoint"] = info.title
sd_models.model_data.forge_loading_parameters = dict(checkpoint_info=info, additional_modules=[], unet_storage_dtype=None)
t = time.perf_counter(); model, _ = sd_models.forge_model_reload()
if mode == "profile":
    report("load", time.perf_counter() - t)
    timed(backend.memory_management, "load_models_gpu"); timed(prompt_parser, "get_learned_conditioning"); timed(prompt_parser, "get_multicond_learned_conditioning")
    timed(sd_samplers_cfg_denoiser.CFGDenoiser, "forward", "one step (CFGDenoiser)"); timed(model.forge_objects.unet.model.diffusion_model, "forward", "  of which UNet")
    timed(type(shared.state), "do_set_current_image", "live preview"); timed(VAE, "decode", "VAE decode"); timed(images, "save_image")

out = tempfile.mkdtemp()
def go(label, cls=processing.StableDiffusionProcessingTxt2Img, **k):
    d = dict(prompt="a cat, (red:1.2) hat", negative_prompt="bad", seed=1, subseed=1, width=W, height=W, steps=3, cfg_scale=7, sampler_name="Euler", scheduler="Simple", outpath_samples=out, outpath_grids=out, do_not_save_grid=True)
    p = cls(**{**d, **k}); p.sd_model = model; shared.state.begin("test"); t = time.perf_counter()
    r = processing.process_images(p); t = time.perf_counter() - t; shared.state.end(); shared.total_tqdm.clear()
    a = [np.asarray(i) for i in r.images]; assert all(x.std() > 0 for x in a), f"{label}: blank image"
    if mode == "profile": report(label, t)
    else: print(f"AB|{label}|{','.join(hashlib.sha256(x.tobytes()).hexdigest()[:10] for x in a)}|{r.infotexts[0]!r}")

if mode == "profile":
    go("1st image"); go("2nd image", seed=2)
else:
    im = Image.fromarray((np.indices((W, W)).sum(0) % 256).astype(np.uint8)).convert("RGB"); mask = Image.new("L", (W, W)); mask.paste(255, (W // 4, W // 4, W // 2, W // 2))
    i2i = dict(cls=processing.StableDiffusionProcessingImg2Img, init_images=[im], denoising_strength=0.7, resize_mode=0); inp = dict(i2i, mask=mask, mask_blur=4, inpainting_fill=1)
    hr = dict(enable_hr=True, hr_scale=1.5, denoising_strength=0.6, hr_second_pass_steps=2)
    go("txt2img"); go("batch", sampler_name="Euler a", batch_size=2, n_iter=2, steps=2); go("DPM++ 2M SDE", sampler_name="DPM++ 2M SDE", scheduler="Karras"); go("DDIM", sampler_name="DDIM", scheduler="Automatic"); go("CFG 1", cfg_scale=1)
    go("hires latent", hr_upscaler="Latent", **hr); go("hires Lanczos", hr_upscaler="Lanczos", **hr); go("img2img", **i2i); go("inpaint whole", inpaint_full_res=False, **inp); go("inpaint masked", inpaint_full_res=True, inpaint_full_res_padding=8, **inp)
