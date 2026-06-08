import gc
import json
import logging
import os
import re
import sys
import time
from typing import Any, Dict, Tuple

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")
os.environ.setdefault("ATTN_BACKEND", "flash_attn")

_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
_COMFY_ROOT = os.path.abspath(os.path.join(_NODE_DIR, "..", ".."))
_VENDORED_DIR = _NODE_DIR
if _VENDORED_DIR not in sys.path:
    sys.path.insert(0, _VENDORED_DIR)

os.environ.setdefault("FLEX_GEMM_AUTOTUNE_CACHE_PATH", os.path.join(_NODE_DIR, "autotune_cache.json"))
os.environ.setdefault("FLEX_GEMM_AUTOTUNER_VERBOSE", "0")

import folder_paths
import numpy as np
import torch
from PIL import Image, ImageOps

try:
    import comfy.model_management as model_management
except Exception:
    model_management = None

try:
    import comfy.utils as comfy_utils
except Exception:
    comfy_utils = None

try:
    from comfy_api.latest import Types as comfy_types
except Exception:
    comfy_types = None


_PIPELINE_CACHE: Dict[Tuple[str, bool, bool], Any] = {}


class _Trellis2Progress:
    def __init__(self, total: int):
        self.total = total
        self.current = 0
        self.active_name = None
        self.active_start = None
        self.pbar = comfy_utils.ProgressBar(total) if comfy_utils is not None else None

    def step(self, name: str) -> None:
        self._finish_active()
        self.active_name = name
        self.active_start = time.perf_counter()
        logging.info("[SimpleTrellis2] Step %s/%s: %s", self.current + 1, self.total, name)
        if self.pbar is not None:
            self.pbar.update_absolute(self.current, self.total)

    def done(self) -> None:
        self._finish_active()
        if self.pbar is not None:
            self.pbar.update_absolute(self.total, self.total)
        logging.info("[SimpleTrellis2] Done.")

    def fail(self) -> None:
        if self.active_name is not None:
            elapsed = time.perf_counter() - self.active_start
            logging.exception("[SimpleTrellis2] Failed during %s after %.1fs", self.active_name, elapsed)

    def _finish_active(self) -> None:
        if self.active_name is None:
            return
        elapsed = time.perf_counter() - self.active_start
        self.current = min(self.current + 1, self.total)
        logging.info("[SimpleTrellis2] Finished %s in %.1fs", self.active_name, elapsed)
        if self.pbar is not None:
            self.pbar.update_absolute(self.current, self.total)
        self.active_name = None
        self.active_start = None


def _resolve_path(path: str) -> str:
    path = os.path.expanduser(path.strip())
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(_COMFY_ROOT, path))


def _safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return text[:80] if text else "trellis2"


def _image_tensor_to_pil(image: torch.Tensor) -> Image.Image:
    if image.ndim != 4:
        raise ValueError(f"Expected ComfyUI IMAGE tensor [B,H,W,C], got {tuple(image.shape)}")
    img = image[0].detach().cpu().float().numpy()
    img = np.clip(img, 0.0, 1.0)
    img = (img * 255.0).round().astype(np.uint8)
    if img.shape[-1] == 4:
        return Image.fromarray(img, mode="RGBA")
    return Image.fromarray(img[..., :3], mode="RGB")


def _pil_to_image_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None,]


def _get_device() -> str:
    if model_management is not None:
        return str(model_management.get_torch_device())
    return "cuda" if torch.cuda.is_available() else "cpu"


def _soft_empty_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if model_management is not None:
        try:
            model_management.soft_empty_cache()
        except Exception:
            pass


def _load_pipeline_config(model_path: str) -> Dict[str, Any]:
    config_path = os.path.join(model_path, "pipeline.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"TRELLIS.2 pipeline config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        return json.load(handle)["args"]


def _model_base_exists(base_path: str) -> bool:
    return os.path.isfile(base_path + ".json") and os.path.isfile(base_path + ".safetensors")


def _candidate_model_bases(model_path: str, model_ref: str):
    rel = model_ref.strip().strip("/")
    basename = os.path.basename(rel)
    yield os.path.join(model_path, rel)
    if "/" in rel:
        yield os.path.join(model_path, "ckpts", basename)
        yield os.path.join(model_path, basename)
    shared_roots = [
        os.path.join(_COMFY_ROOT, "models", "trellis2"),
        os.path.join(_COMFY_ROOT, "models", "pixal3d"),
        os.path.join(_COMFY_ROOT, "models", "Pixal3D"),
    ]
    for root_dir in shared_roots:
        yield os.path.join(root_dir, rel)
        if "/" in rel:
            yield os.path.join(root_dir, "ckpts", basename)
            yield os.path.join(root_dir, basename)


def _resolve_model_ref(model_path: str, model_ref: str, allow_hf_download: bool) -> str:
    for candidate in _candidate_model_bases(model_path, model_ref):
        if _model_base_exists(candidate):
            return candidate
    if allow_hf_download:
        logging.warning("[SimpleTrellis2] Falling back to Hugging Face for model: %s", model_ref)
        return model_ref
    checked = []
    for candidate in _candidate_model_bases(model_path, model_ref):
        checked.append(candidate + ".safetensors")
        if len(checked) >= 6:
            break
    raise FileNotFoundError(
        "TRELLIS.2 model file not found for '%s'. Checked examples: %s. "
        "Download the model files under models/trellis2 or enable allow_hf_download."
        % (model_ref, ", ".join(checked))
    )


def _local_dir(candidates):
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return None


def _resolve_helper_model(model_path: str, model_ref: str, kind: str, allow_hf_download: bool) -> str:
    if kind == "dino":
        candidates = [
            os.path.join(model_path, "facebook_dinov3-vitl16-pretrain-lvd1689m"),
            os.path.join(model_path, "dinov3-vitl16-pretrain-lvd1689m"),
            os.path.join(model_path, "camenduru_dinov3-vitl16-pretrain-lvd1689m"),
            os.path.join(_COMFY_ROOT, "models", "trellis2", "camenduru_dinov3-vitl16-pretrain-lvd1689m"),
            os.path.join(_COMFY_ROOT, "models", "pixal3d", "camenduru_dinov3-vitl16-pretrain-lvd1689m"),
            os.path.join(_COMFY_ROOT, "models", "pixal3d", "TencentARC_Pixal3D", "camenduru_dinov3-vitl16-pretrain-lvd1689m"),
            os.path.join(_COMFY_ROOT, "models", "Pixal3D", "camenduru_dinov3-vitl16-pretrain-lvd1689m"),
        ]
    else:
        candidates = [
            os.path.join(model_path, "briaai_RMBG-2.0"),
            os.path.join(model_path, "RMBG-2.0"),
            os.path.join(_COMFY_ROOT, "models", "trellis2", "briaai_RMBG-2.0"),
            os.path.join(_COMFY_ROOT, "models", "pixal3d", "briaai_RMBG-2.0"),
            os.path.join(_COMFY_ROOT, "models", "pixal3d", "TencentARC_Pixal3D", "briaai_RMBG-2.0"),
            os.path.join(_COMFY_ROOT, "models", "Pixal3D", "briaai_RMBG-2.0"),
            os.path.join(_COMFY_ROOT, "models", "RMBG", "RMBG-2.0"),
            os.path.join(_COMFY_ROOT, "models", "rembg", "RMBG-2.0"),
            os.path.join(_COMFY_ROOT, "models", "rmbg", "RMBG-2.0"),
        ]
    found = _local_dir(candidates)
    if found is not None:
        return found
    if allow_hf_download:
        logging.warning("[SimpleTrellis2] Falling back to Hugging Face for helper model: %s", model_ref)
        return model_ref
    raise FileNotFoundError(
        f"TRELLIS.2 helper model not found for {model_ref}. "
        f"Expected one of: {', '.join(candidates[:3])}. "
        "Download it locally or enable allow_hf_download."
    )


def _build_pipeline_from_local(model_path: str, low_vram: bool, allow_hf_download: bool):
    from trellis2 import models as trellis_models
    from trellis2.modules import image_feature_extractor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg, samplers

    args = _load_pipeline_config(model_path)
    loaded_models = {}
    for key, model_ref in args["models"].items():
        if key not in Trellis2ImageTo3DPipeline.model_names_to_load:
            continue
        resolved_ref = _resolve_model_ref(model_path, model_ref, allow_hf_download)
        load_start = time.perf_counter()
        logging.info("[SimpleTrellis2] Loading core model %s from %s", key, resolved_ref)
        loaded_models[key] = trellis_models.from_pretrained(resolved_ref)
        logging.info("[SimpleTrellis2] Loaded core model %s in %.1fs", key, time.perf_counter() - load_start)

    pipeline = Trellis2ImageTo3DPipeline(loaded_models)
    pipeline._pretrained_args = args
    pipeline.sparse_structure_sampler = getattr(samplers, args["sparse_structure_sampler"]["name"])(
        **args["sparse_structure_sampler"]["args"]
    )
    pipeline.sparse_structure_sampler_params = args["sparse_structure_sampler"]["params"]
    pipeline.shape_slat_sampler = getattr(samplers, args["shape_slat_sampler"]["name"])(
        **args["shape_slat_sampler"]["args"]
    )
    pipeline.shape_slat_sampler_params = args["shape_slat_sampler"]["params"]
    pipeline.tex_slat_sampler = getattr(samplers, args["tex_slat_sampler"]["name"])(
        **args["tex_slat_sampler"]["args"]
    )
    pipeline.tex_slat_sampler_params = args["tex_slat_sampler"]["params"]
    pipeline.shape_slat_normalization = args["shape_slat_normalization"]
    pipeline.tex_slat_normalization = args["tex_slat_normalization"]

    image_cond_args = dict(args["image_cond_model"]["args"])
    image_cond_args["model_name"] = _resolve_helper_model(
        model_path,
        image_cond_args.get("model_name", "facebook/dinov3-vitl16-pretrain-lvd1689m"),
        "dino",
        allow_hf_download,
    )
    pipeline.image_cond_model = getattr(image_feature_extractor, args["image_cond_model"]["name"])(**image_cond_args)

    rembg_args = dict(args["rembg_model"]["args"])
    rembg_args["model_name"] = _resolve_helper_model(
        model_path,
        rembg_args.get("model_name", "briaai/RMBG-2.0"),
        "rembg",
        allow_hf_download,
    )
    pipeline.rembg_model = getattr(rembg, args["rembg_model"]["name"])(**rembg_args)

    pipeline.low_vram = bool(low_vram)
    pipeline.default_pipeline_type = args.get("default_pipeline_type", "1024_cascade")
    pipeline.pbr_attr_layout = {
        "base_color": slice(0, 3),
        "metallic": slice(3, 4),
        "roughness": slice(4, 5),
        "alpha": slice(5, 6),
    }
    pipeline._device = "cpu"
    return pipeline


def _get_pipeline(model_path: str, low_vram: bool, allow_hf_download: bool):
    cache_key = (model_path, bool(low_vram), bool(allow_hf_download))
    cached = _PIPELINE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    logging.info("[SimpleTrellis2] Loading TRELLIS.2 pipeline from %s", model_path)
    pipeline = _build_pipeline_from_local(model_path, low_vram=low_vram, allow_hf_download=allow_hf_download)
    device = torch.device(_get_device())
    if low_vram:
        pipeline._device = device
        pipeline.low_vram = True
    else:
        pipeline.low_vram = False
        pipeline.to(device)
    _PIPELINE_CACHE[cache_key] = pipeline
    return pipeline


def _clear_pipeline_cache() -> None:
    for pipeline in _PIPELINE_CACHE.values():
        try:
            pipeline.cpu()
        except Exception:
            pass
    _PIPELINE_CACHE.clear()
    _soft_empty_cache()


def _export_glb(
    mesh,
    output_path: str,
    decimation_target: int,
    texture_size: int,
    remesh: bool,
    use_webp: bool,
) -> None:
    import o_voxel

    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=int(decimation_target),
        texture_size=int(texture_size),
        remesh=bool(remesh),
        remesh_band=1,
        remesh_project=0,
        verbose=True,
        use_tqdm=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    glb.export(output_path, extension_webp=bool(use_webp))


def _trellis_mesh_to_comfy_mesh(mesh):
    if comfy_types is None:
        raise RuntimeError("ComfyUI MESH type is unavailable; please update ComfyUI.")

    vertices = mesh.vertices.detach().float().cpu()
    faces = mesh.faces.detach().long().cpu()

    vertex_colors = None
    if hasattr(mesh, "query_vertex_attrs"):
        try:
            attrs = mesh.query_vertex_attrs()
            base_color = getattr(mesh, "layout", {}).get("base_color", slice(0, 3))
            vertex_colors = attrs[:, base_color].detach().float().clamp(0.0, 1.0).cpu()
            if vertex_colors.shape[-1] not in (3, 4):
                logging.warning("[SimpleTrellis2] Ignoring unsupported vertex color shape: %s", tuple(vertex_colors.shape))
                vertex_colors = None
        except Exception:
            logging.exception("[SimpleTrellis2] Failed to query vertex colors; exporting geometry only.")

    return comfy_types.MESH(
        vertices=vertices.unsqueeze(0),
        faces=faces.unsqueeze(0),
        vertex_colors=vertex_colors.unsqueeze(0) if vertex_colors is not None else None,
        unlit=vertex_colors is not None,
    )


class SimpleTrellis2ImageToGLB:
    CATEGORY = "Trellis2/Simple"
    RETURN_TYPES = ("STRING", "IMAGE", "MESH")
    RETURN_NAMES = ("glb_path", "preprocessed_image", "mesh")
    FUNCTION = "generate"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_path": ("STRING", {"default": "models/trellis2"}),
                "resolution": (["512", "1024", "1024_cascade", "1536_cascade"], {"default": "1024_cascade"}),
                "low_vram": ("BOOLEAN", {"default": True}),
                "sampling_steps": ("INT", {"default": 12, "min": 1, "max": 50}),
                "ss_guidance": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.1}),
                "shape_guidance": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.1}),
                "tex_guidance": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "max_num_tokens": ("INT", {"default": 49152, "min": 4096, "max": 196608, "step": 1024}),
                "texture_size": ([1024, 2048, 4096], {"default": 2048}),
                "decimation_target": ("INT", {"default": 500000, "min": 10000, "max": 2000000, "step": 10000}),
                "remesh": ("BOOLEAN", {"default": True}),
                "use_webp_texture": ("BOOLEAN", {"default": True}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "allow_hf_download": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "trellis2"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    def generate(
        self,
        image,
        model_path: str,
        resolution: str,
        low_vram: bool,
        sampling_steps: int,
        ss_guidance: float,
        shape_guidance: float,
        tex_guidance: float,
        max_num_tokens: int,
        texture_size: int,
        decimation_target: int,
        remesh: bool,
        use_webp_texture: bool,
        keep_model_loaded: bool,
        allow_hf_download: bool,
        filename_prefix: str,
        seed: int,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("TRELLIS.2 requires CUDA.")

        progress = _Trellis2Progress(6)
        try:
            progress.step("prepare inputs")
            model_path_abs = _resolve_path(model_path)
            if not os.path.isdir(model_path_abs):
                raise FileNotFoundError(f"TRELLIS.2 model directory not found: {model_path_abs}")

            output_dir = folder_paths.get_output_directory()
            basename = f"{_safe_name(filename_prefix)}_{int(time.time() * 1000)}_s{int(seed)}.glb"
            output_path = os.path.join(output_dir, basename)
            pil_image = ImageOps.exif_transpose(_image_tensor_to_pil(image))

            progress.step("load TRELLIS.2 pipeline")
            pipeline = _get_pipeline(model_path_abs, bool(low_vram), bool(allow_hf_download))

            progress.step("preprocess image / remove background")
            logging.info("[SimpleTrellis2] Preprocessing image")
            preprocessed = pipeline.preprocess_image(pil_image)

            progress.step(f"run TRELLIS.2 sampler/decode ({resolution}, {sampling_steps} steps)")
            torch.manual_seed(int(seed))
            ss_sampler = {
                "steps": int(sampling_steps),
                "guidance_strength": float(ss_guidance),
                "guidance_rescale": 0.7,
                "guidance_interval": [0.6, 1.0],
                "rescale_t": 5.0,
            }
            shape_sampler = {
                "steps": int(sampling_steps),
                "guidance_strength": float(shape_guidance),
                "guidance_rescale": 0.5,
                "guidance_interval": [0.6, 1.0],
                "rescale_t": 3.0,
            }
            tex_sampler = {
                "steps": int(sampling_steps),
                "guidance_strength": float(tex_guidance),
                "guidance_rescale": 0.0,
                "guidance_interval": [0.6, 0.9],
                "rescale_t": 3.0,
            }
            mesh_list, (_shape_slat, _tex_slat, _actual_resolution) = pipeline.run(
                preprocessed,
                seed=int(seed),
                sparse_structure_sampler_params=ss_sampler,
                shape_slat_sampler_params=shape_sampler,
                tex_slat_sampler_params=tex_sampler,
                preprocess_image=False,
                return_latent=True,
                pipeline_type=resolution,
                max_num_tokens=int(max_num_tokens),
            )
            mesh = mesh_list[0]

            progress.step("export GLB / prepare mesh")
            logging.info("[SimpleTrellis2] Exporting GLB to %s", output_path)
            _export_glb(
                mesh,
                output_path,
                decimation_target=int(decimation_target),
                texture_size=int(texture_size),
                remesh=bool(remesh),
                use_webp=bool(use_webp_texture),
            )
            logging.info("[SimpleTrellis2] Converting TRELLIS.2 output to ComfyUI MESH")
            comfy_mesh = _trellis_mesh_to_comfy_mesh(mesh)

            progress.step("cleanup")
            del mesh_list, mesh, _shape_slat, _tex_slat
            if not keep_model_loaded:
                _clear_pipeline_cache()
            else:
                _soft_empty_cache()

            progress.done()
            return {
                "ui": {
                    "3d": [
                        {
                            "filename": basename,
                            "subfolder": "",
                            "type": "output",
                        }
                    ]
                },
                "result": (output_path, _pil_to_image_tensor(preprocessed), comfy_mesh),
            }
        except Exception:
            progress.fail()
            raise


class SimpleTrellis2ClearCache:
    CATEGORY = "Trellis2/Simple"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "clear"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def clear(self):
        _clear_pipeline_cache()
        return ("SimpleTrellis2 cache cleared.",)


NODE_CLASS_MAPPINGS = {
    "SimpleTrellis2ImageToGLB": SimpleTrellis2ImageToGLB,
    "SimpleTrellis2ClearCache": SimpleTrellis2ClearCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SimpleTrellis2ImageToGLB": "Simple Trellis2 Image to GLB + Mesh",
    "SimpleTrellis2ClearCache": "Simple Trellis2 Clear Cache",
}
