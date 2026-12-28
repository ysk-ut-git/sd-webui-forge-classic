"""Check on CPU that torch.compile keeps the SDXL UNet in one graph (small width, random weights, PyTorch attention).
python dev-notes/tests/compile_graph.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boot
import torch
from backend import attention
from backend.nn import unet
from backend.operations import using_forge_operations

unet.attention_function = attention.attention_pytorch
cfg = dict(in_channels=4, model_channels=64, out_channels=4, num_res_blocks=[2, 2, 2], channel_mult=(1, 2, 4), num_head_channels=32, use_spatial_transformer=True, transformer_depth=[0, 0, 2, 2, 10, 10], transformer_depth_output=[0, 0, 0, 2, 2, 2, 10, 10, 10], transformer_depth_middle=10, context_dim=64, use_linear_in_transformer=True, num_classes="sequential", adm_in_channels=64)
torch.manual_seed(0)
with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32): model = unet.IntegratedUNet2DConditionModel(**cfg)
for p in model.parameters(): torch.nn.init.normal_(p, std=0.02)
model.eval().requires_grad_(False)

def run(f, size, sigma=1.0):
    torch.manual_seed(1)
    opts = {"cond_or_uncond": [1, 0], "sigmas": torch.full((1,), sigma), "cond_mark": torch.ones(2), "cond_indices": [1], "uncond_indices": [0]}
    return f(torch.randn(2, 4, size, size), torch.tensor([500.0, 500.0]), context=torch.randn(2, 77, 64), y=torch.randn(2, 64), control=None, transformer_options=opts)

graphs = []
def backend(gm, _): graphs.append(gm); return gm

with torch.inference_mode():
    info = run(torch._dynamo.explain(model), 16)
    assert (info.graph_count, info.graph_break_count) == (1, 0), info
    torch._dynamo.reset(); compiled = torch.compile(model, backend=backend, dynamic=False)
    assert torch.equal(run(model, 16), run(compiled, 16)) and len(graphs) == 1
    for sigma in (2.0, 3.0): run(compiled, 16, sigma)
    assert len(graphs) == 1, "recompiled between steps"
    run(compiled, 24); assert len(graphs) == 2, "new resolution"
    run(compiled, 16); assert len(graphs) == 2, "recompiled for a known resolution"
print("ok: 1 graph, 0 breaks, 1 compile per resolution")
