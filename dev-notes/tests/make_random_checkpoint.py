"""Write an SD1.5-shaped checkpoint with random weights (2.1 GB). The images are meaningless, but the real code path runs.
python dev-notes/tests/make_random_checkpoint.py OUT.safetensors"""
import os, sys
out = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boot
import torch
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel
from backend.nn.clip import IntegratedCLIP
from backend.nn.unet import IntegratedUNet2DConditionModel
from backend.nn.vae import IntegratedAutoencoderKL

HF = "backend/huggingface/runwayml/stable-diffusion-v1-5/"
torch.manual_seed(0)
unet = IntegratedUNet2DConditionModel(in_channels=4, model_channels=320, out_channels=4, num_res_blocks=2, channel_mult=(1, 2, 4, 4), use_spatial_transformer=True, transformer_depth=[1] * 6 + [0] * 2, transformer_depth_middle=1, transformer_depth_output=[1] * 9 + [0] * 3, context_dim=768, num_heads=8, num_head_channels=-1)
vae = IntegratedAutoencoderKL.from_config(IntegratedAutoencoderKL.load_config(HF + "vae"))
clip = IntegratedCLIP(CLIPTextModel, CLIPTextConfig.from_pretrained(HF + "text_encoder"))
sd = {}
for prefix, model in (("model.diffusion_model.", unet), ("first_stage_model.", vae), ("cond_stage_model.", clip)):
    for k, v in model.state_dict().items():
        if "logit_scale" not in k and "text_projection" not in k:
            sd[prefix + k] = (v.half() if v.is_floating_point() else v).contiguous().clone()

# Keep the values finite, as in a trained model: without this everything turns into NaN, and NaN images always "match".
sd["cond_stage_model.transformer.text_model.final_layer_norm.bias"] += 0.1  # Emphasis divides by the mean
w, b = sd["first_stage_model.quant_conv.weight"], sd["first_stage_model.quant_conv.bias"]
w *= 0.02; b *= 0.02; w[4:] = 0; b[4:] = -30  # small latent, almost no posterior noise
save_file(sd, out)
print(out, f"{sum(v.numel() * v.element_size() for v in sd.values()) / 1e9:.2f} GB")
