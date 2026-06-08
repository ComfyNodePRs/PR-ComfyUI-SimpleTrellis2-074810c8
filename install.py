#!/usr/bin/env python3
import argparse
import importlib
import os
import platform
import subprocess
import sys
from pathlib import Path

NODE_DIR = Path(__file__).resolve().parent
COMFY_ROOT = NODE_DIR.parents[1]
PYTHON = sys.executable
if str(NODE_DIR) not in sys.path:
    sys.path.insert(0, str(NODE_DIR))
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

PURE_REQUIREMENTS = [
    "pillow>=11.0.0",
    "imageio>=2.37.0",
    "imageio-ffmpeg>=0.6.0",
    "tqdm>=4.67.0",
    "easydict>=1.13",
    "opencv-python-headless>=4.8.0",
    "trimesh[easy]>=4.6.0",
    "transformers>=4.57.0",
    "zstandard>=0.23.0",
    "kornia>=0.8.0",
    "timm>=1.0.0",
    "diffusers>=0.36.0",
    "accelerate>=1.0.0",
    "plyfile>=1.1.0",
    "safetensors>=0.4.0",
    "huggingface-hub>=0.34.0",
    "pymeshlab>=2023.12",
    "lpips>=0.1.4",
    "ninja>=1.11.0",
    "scipy>=1.14.0",
    "matplotlib>=3.9.0",
    "comfy-3d-viewers>=0.2.44",
]

UTILS3D_WHEEL = "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl"

# Prebuilt Linux wheels for Python 3.12 + torch 2.8.0 + CUDA 12.8.
CUDA_WHEELS = [
    ("flex_gemm", "https://github.com/PozzettiAndrea/flexgemm-wheels/releases/download/cu128-torch280/flex_gemm-0.0.1+cu128torch28-cp312-cp312-linux_x86_64.whl"),
    ("cumesh", "https://github.com/PozzettiAndrea/cumesh-wheels/releases/download/cu128-torch280/cumesh-0.0.1+cu128torch28-cp312-cp312-linux_x86_64.whl"),
    ("nvdiffrast.torch", "https://github.com/PozzettiAndrea/nvdiffrast-full-wheels/releases/download/cu128-torch280/nvdiffrast-0.4.0+cu128torch28-cp312-cp312-linux_x86_64.whl"),
    ("nvdiffrec_render", "https://github.com/PozzettiAndrea/nvdiffrec_render-wheels/releases/download/cu128-torch280/nvdiffrec_render-0.0.1+cu128torch28-cp312-cp312-linux_x86_64.whl"),
    ("o_voxel", "https://github.com/PozzettiAndrea/ovoxel-wheels/releases/download/cu128-torch280/o_voxel-0.0.1+cu128torch28-cp312-cp312-linux_x86_64.whl"),
]

FLASH_ATTN_SPEC = "flash-attn==2.7.3"

CHECK_IMPORTS = [
    ("PIL", "pillow"),
    ("numpy", "numpy"),
    ("cv2", "opencv"),
    ("imageio", "imageio"),
    ("tqdm", "tqdm"),
    ("easydict", "easydict"),
    ("trimesh", "trimesh"),
    ("transformers", "transformers"),
    ("torchvision", "torchvision"),
    ("safetensors.torch", "safetensors"),
    ("huggingface_hub", "huggingface-hub"),
    ("kornia", "kornia"),
    ("timm", "timm"),
    ("plyfile", "plyfile"),
    ("pymeshlab", "pymeshlab"),
    ("lpips", "lpips"),
    ("utils3d", "utils3d"),
    ("flash_attn", "flash-attn"),
    ("flex_gemm", "flex_gemm"),
    ("flex_gemm.ops.grid_sample", "flex_gemm grid_sample"),
    ("cumesh", "cumesh"),
    ("nvdiffrast.torch", "nvdiffrast"),
    ("nvdiffrec_render", "nvdiffrec_render"),
    ("o_voxel", "o_voxel"),
    ("o_voxel.postprocess", "o_voxel.postprocess"),
    ("comfy_api.latest", "ComfyUI typed API"),
    ("trellis2.pipelines", "vendored trellis2"),
]

MODEL_WARNINGS = [
    "models/trellis2/pipeline.json",
    "models/trellis2/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "models/trellis2/ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
    "models/trellis2/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "models/trellis2/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "models/trellis2/ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
    "models/trellis2/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
    "models/trellis2/ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "models/trellis2/ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
]

MODEL_PATH_GROUPS = [
    (
        "DINOv3 helper",
        [
            "models/trellis2/camenduru_dinov3-vitl16-pretrain-lvd1689m",
            "models/pixal3d/camenduru_dinov3-vitl16-pretrain-lvd1689m",
            "models/pixal3d/TencentARC_Pixal3D/camenduru_dinov3-vitl16-pretrain-lvd1689m",
        ],
    ),
    (
        "RMBG helper",
        [
            "models/trellis2/briaai_RMBG-2.0",
            "models/pixal3d/briaai_RMBG-2.0",
            "models/pixal3d/TencentARC_Pixal3D/briaai_RMBG-2.0",
            "models/RMBG/RMBG-2.0",
            "models/rembg/RMBG-2.0",
            "models/rmbg/RMBG-2.0",
        ],
    ),
]


def log(message: str) -> None:
    print(f"[SimpleTrellis2 install] {message}", flush=True)


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    log("$ " + " ".join(cmd))
    subprocess.check_call(cmd, env=env)


def pip_install(args: list[str], env: dict[str, str] | None = None) -> None:
    run([PYTHON, "-m", "pip", "install", *args], env=env)


def import_ok(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def import_error(module_name: str) -> str:
    try:
        importlib.import_module(module_name)
        return ""
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def torch_info() -> tuple[object | None, str, str, bool]:
    try:
        import torch
    except Exception:
        return None, "missing", "missing", False
    return torch, torch.__version__, str(torch.version.cuda), bool(torch.cuda.is_available())


def wheel_stack_supported() -> tuple[bool, str]:
    torch, torch_version, cuda_version, _cuda_ok = torch_info()
    if torch is None:
        return False, "torch is not installed"
    if not sys.platform.startswith("linux"):
        return False, f"unsupported platform {sys.platform}; bundled wheels are Linux only"
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        return False, f"unsupported CPU arch {platform.machine()}; bundled wheels are x86_64 only"
    if sys.version_info[:2] != (3, 12):
        return False, f"unsupported Python {sys.version_info.major}.{sys.version_info.minor}; bundled wheels are cp312"
    if not torch_version.startswith("2.8.0"):
        return False, f"unsupported torch {torch_version}; bundled wheels require torch 2.8.0"
    if not cuda_version.startswith("12.8"):
        return False, f"unsupported torch CUDA {cuda_version}; bundled wheels require cu128"
    return True, "Linux x86_64 + Python 3.12 + torch 2.8.0 + CUDA 12.8"


def ensure_torch_present() -> None:
    torch, torch_version, cuda_version, cuda_ok = torch_info()
    if torch is None:
        raise SystemExit("torch is not installed. Install the matching ComfyUI torch build first; this installer will not install torch.")
    log(f"Python: {sys.version.split()[0]} at {PYTHON}")
    log(f"Torch: {torch_version}, torch CUDA: {cuda_version}, cuda_available={cuda_ok}")
    if not cuda_ok:
        log("WARNING: torch.cuda.is_available() is False. Install may finish, but TRELLIS.2 inference requires CUDA.")


def install_if_missing(module_name: str, pip_args: list[str], force: bool = False, env: dict[str, str] | None = None) -> None:
    if not force and import_ok(module_name):
        log(f"OK: {module_name}")
        return
    pip_install(pip_args, env=env)


def install(args: argparse.Namespace) -> None:
    ensure_torch_present()

    log("Installing pure Python dependencies; torch will not be installed or upgraded by this script.")
    if args.upgrade_build_tools:
        pip_install(["--upgrade", "pip", "setuptools", "wheel"])
    else:
        log("Skipping pip/setuptools/wheel upgrade. Use --upgrade-build-tools if your build tools are too old.")
    pip_install(["--upgrade-strategy", "only-if-needed", *PURE_REQUIREMENTS])

    install_if_missing("utils3d", [UTILS3D_WHEEL], force=args.force)

    supported, reason = wheel_stack_supported()
    if args.skip_cuda_wheels:
        log("Skipping CUDA extension wheels because --skip-cuda-wheels was set.")
    elif not supported:
        log(f"Skipping bundled CUDA wheels: {reason}")
    else:
        log(f"Installing CUDA extension wheels for {reason}")
        for module_name, wheel_url in CUDA_WHEELS:
            install_if_missing(module_name, [wheel_url], force=args.force)
        install_if_missing("flash_attn", [FLASH_ATTN_SPEC, "--no-build-isolation"], force=args.force)


def check_environment() -> bool:
    ok = True
    ensure_torch_present()
    for module_name, label in CHECK_IMPORTS:
        error = import_error(module_name)
        if error:
            ok = False
            log(f"FAIL: {label} ({module_name}) -> {error}")
        else:
            log(f"OK: {label}")

    for rel in MODEL_WARNINGS:
        path = COMFY_ROOT / rel
        if path.exists():
            log(f"OK model path: {rel}")
        else:
            log(f"WARN missing model path: {rel}")

    for label, candidates in MODEL_PATH_GROUPS:
        found = next((rel for rel in candidates if (COMFY_ROOT / rel).exists()), None)
        if found:
            log(f"OK model path: {label} -> {found}")
        else:
            log(f"WARN missing model path: {label}; checked: {', '.join(candidates)}")

    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Install dependencies for ComfyUI-SimpleTrellis2.")
    parser.add_argument("--check", action="store_true", help="Only check imports and model paths; do not install anything.")
    parser.add_argument("--force", action="store_true", help="Reinstall special packages/wheels even if their imports already work.")
    parser.add_argument("--skip-cuda-wheels", action="store_true", help="Skip CUDA extension wheels and flash-attn.")
    parser.add_argument("--upgrade-build-tools", action="store_true", help="Also upgrade pip, setuptools, and wheel before installing dependencies.")
    args = parser.parse_args()

    log(f"Node dir: {NODE_DIR}")
    log(f"ComfyUI root: {COMFY_ROOT}")

    if args.check:
        return 0 if check_environment() else 1

    install(args)
    log("Running final dependency check...")
    if not check_environment():
        log("Install finished, but one or more checks failed. Read the FAIL lines above.")
        return 1

    log("Done. Restart ComfyUI before using the node.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
