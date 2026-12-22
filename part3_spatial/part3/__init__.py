"""Part III: does the spatial layout of observed pixels matter for weak diffusion priors?

Modules
-------
config      Load ``config.yaml`` and enumerate the experiment grid (conditions and tasks).
masks       Exact-count mask generators and geometric coverage features.
diffusion   Noise schedule, the differentiable 3-step DDIM sampler and DDPM model loading.
optim       AdamOnSphere, the optimizer of the original method.
methods     The two reconstruction methods: ``ours`` (weak prior + noise optimisation) and ``dps``.
measurement Deterministic measurement creation shared by every method and prior.
metrics     PSNR / SSIM / LPIPS, computed exactly as in Part I (pyiqa).
tasks       Output paths, completion checks and the file-based claim protocol.
worker      One process per device: claims tasks and runs them until none are left.
launcher    Starts one worker per GPU (any number of GPUs, any number of servers).
analysis    Validation, statistics and figures for the hypotheses H1-H5.
"""

__version__ = "1.0.1"
