import io
import json
import math
import os
from typing import Literal, Optional
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, HttpUrl

app = FastAPI()

PRESETS_PATH = os.getenv("PRESETS_PATH", "/app/presets.json")
FONT_DIR = os.getenv("FONT_DIR", "/app/font")
LOGO_DIR = os.getenv("LOGO_DIR", "/app/assets/logos")
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(25 * 1024 * 1024)))
ALLOWED_REMOTE_HOSTS = {
    h.strip().lower()
    for h in os.getenv("ALLOWED_REMOTE_HOSTS", "").split(",")
    if h.strip()
}

DEFAULT_PRESETS = {
    "confidential_text": {
        "type": "text",
        "text": "CONFIDENTIAL",
        "font_family": "NanumGothic",
        "font_file": "NanumGothic.ttf",
        "font_size": 48,
        "color": "#000000",
        "opacity": 0.5,
        "spacing": 100,
        "angle": 45,
        "offset_x": 0,
        "offset_y": 0,
    },
    "logo_tile_default": {
        "type": "image",
        "mode": "tile",
        "image_asset": "logo_white.png",
        "scale": 0.2,
        "opacity": 0.5,
        "spacing": 100,
        "angle": 45,
        "mirror_x": False,
        "mirror_y": False,
        "offset_x": 0,
        "offset_y": 0,
    },
    "logo_corner_default": {
        "type": "image",
        "mode": "single",
        "image_asset": "logo_white.png",
        "opacity": 0.85,
        "angle": 0,
        "mirror_x": False,
        "mirror_y": False,
        "offset_x": 0,
        "offset_y": 0,
        "position": "top_right",
        "box_width_ratio": 0.12,
        "box_height_ratio": 0.12,
        "margin_x_ratio": 0.03,
        "margin_y_ratio": 0.03,
    },
}


class WatermarkUrlRequest(BaseModel):
    image_url: HttpUrl
    preset: str
    text: Optional[str] = None
    quality: int = 92
    output_format: Optional[Literal["jpeg", "png", "webp"]] = None


def load_presets() -> dict:
    if os.path.exists(PRESETS_PATH):
        try:
            with open(PRESETS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("presets.json must be an object")
            return data
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"invalid presets.json: {e}")
    return DEFAULT_PRESETS


def get_preset(name: str) -> dict:
    presets = load_presets()
    if name not in presets:
        raise HTTPException(status_code=400, detail=f"unknown preset: {name}")
    preset = presets[name]
    if not isinstance(preset, dict):
        raise HTTPException(status_code=400, detail=f"invalid preset format: {name}")
    return preset


def clamp_float(value, min_value, max_value) -> float:
    try:
        value = float(value)
    except Exception:
        value = min_value
    return max(min_value, min(max_value, value))


def clamp_int(value, min_value, max_value) -> int:
    try:
        value = int(value)
    except Exception:
        value = min_value
    return max(min_value, min(max_value, value))


def hex_to_rgba(hex_color: str, alpha: int = 255):
    c = (hex_color or "#000000").strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return (0, 0, 0, alpha)
    try:
        r = int(c[0:2], 16)
        g = int(c[2:4], 16)
        b = int(c[4:6], 16)
        return (r, g, b, alpha)
    except Exception:
        return (0, 0, 0, alpha)


def validate_quality(q: int):
    if not (1 <= int(q) <= 100):
        raise HTTPException(status_code=400, detail="quality must be 1~100")


def ensure_allowed_remote_host(url: str):
    if not ALLOWED_REMOTE_HOSTS:
        return
    host = (urlparse(url).hostname or "").lower()
    if host not in ALLOWED_REMOTE_HOSTS:
        raise HTTPException(status_code=400, detail=f"remote host not allowed: {host}")


def load_font(font_file: Optional[str], font_size: int):
    font_size = clamp_int(font_size, 8, 600)
    if font_file:
        font_path = os.path.join(FONT_DIR, font_file)
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, font_size)
            except Exception:
                pass
    return ImageFont.load_default()


def create_text_tile(cfg: dict, override_text: Optional[str]) -> Image.Image:
    text = (override_text or cfg.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text preset requires text value")

    font_size = clamp_int(cfg.get("font_size", 48), 8, 600)
    font = load_font(cfg.get("font_file"), font_size)
    opacity = clamp_float(cfg.get("opacity", 0.5), 0.0, 1.0)
    color = hex_to_rgba(cfg.get("color", "#000000"), int(opacity * 255))

    dummy = Image.new("RGBA", (10, 10), (255, 255, 255, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    pad_x = max(8, int(font_size * 0.35))
    pad_y = max(8, int(font_size * 0.25))

    tile = Image.new(
        "RGBA",
        (text_w + pad_x * 2, text_h + pad_y * 2),
        (255, 255, 255, 0),
    )
    draw = ImageDraw.Draw(tile)
    draw.text(
        (pad_x - bbox[0], pad_y - bbox[1]),
        text,
        font=font,
        fill=color,
    )
    return tile


def load_logo_base(cfg: dict) -> Image.Image:
    image_asset = (cfg.get("image_asset") or "").strip()
    if not image_asset:
        raise HTTPException(status_code=400, detail="image preset requires image_asset")

    logo_path = os.path.join(LOGO_DIR, image_asset)
    if not os.path.exists(logo_path):
        raise HTTPException(status_code=400, detail=f"logo file not found: {image_asset}")

    try:
        logo = Image.open(logo_path).convert("RGBA")
    except Exception:
        raise HTTPException(status_code=400, detail=f"failed to open logo: {image_asset}")

    if bool(cfg.get("mirror_x", False)):
        logo = ImageOps.mirror(logo)
    if bool(cfg.get("mirror_y", False)):
        logo = ImageOps.flip(logo)

    return logo


def apply_opacity(image: Image.Image, opacity: float) -> Image.Image:
    opacity = clamp_float(opacity, 0.0, 1.0)
    if opacity >= 1.0:
        return image
    image = image.copy()
    alpha = image.getchannel("A")
    alpha = alpha.point(lambda p: int(p * opacity))
    image.putalpha(alpha)
    return image


def create_image_tile(cfg: dict) -> Image.Image:
    logo = load_logo_base(cfg)

    scale = clamp_float(cfg.get("scale", 0.2), 0.01, 20.0)
    new_w = max(1, int(round(logo.width * scale)))
    new_h = max(1, int(round(logo.height * scale)))
    logo = logo.resize((new_w, new_h), Image.Resampling.LANCZOS)

    opacity = clamp_float(cfg.get("opacity", 0.5), 0.0, 1.0)
    logo = apply_opacity(logo, opacity)

    return logo


def translate_overlay_no_wrap(im: Image.Image, dx: int, dy: int) -> Image.Image:
    w, h = im.size
    out = Image.new("RGBA", (w, h), (255, 255, 255, 0))

    if abs(dx) >= w or abs(dy) >= h:
        return out

    copy_w = w - abs(dx)
    copy_h = h - abs(dy)

    src_x = max(0, -dx)
    src_y = max(0, -dy)
    dst_x = max(0, dx)
    dst_y = max(0, dy)

    region = im.crop((src_x, src_y, src_x + copy_w, src_y + copy_h))
    out.paste(region, (dst_x, dst_y), region)
    return out


def build_overlay(base_size, tile: Image.Image, cfg: dict) -> Image.Image:
    w, h = base_size
    spacing = clamp_int(cfg.get("spacing", 100), 0, 5000)
    angle = float(cfg.get("angle", 45))
    offset_x = clamp_int(cfg.get("offset_x", 0), -10000, 10000)
    offset_y = clamp_int(cfg.get("offset_y", 0), -10000, 10000)

    step_x = max(1, tile.width + spacing)
    step_y = max(1, tile.height + spacing)

    diag = int(math.ceil(math.hypot(w, h)))
    work_w = max(w, diag * 2)
    work_h = max(h, diag * 2)

    overlay = Image.new("RGBA", (work_w, work_h), (255, 255, 255, 0))

    for y in range(-step_y, work_h + step_y, step_y):
        for x in range(-step_x, work_w + step_x, step_x):
            overlay.alpha_composite(tile, (x, y))

    if angle % 360 != 0:
        overlay = overlay.rotate(
            -angle,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            center=(work_w / 2, work_h / 2),
        )

    left = (work_w - w) // 2
    top = (work_h - h) // 2
    cropped = overlay.crop((left, top, left + w, top + h))

    if offset_x != 0 or offset_y != 0:
        cropped = translate_overlay_no_wrap(cropped, offset_x, offset_y)

    return cropped


def build_single_logo_overlay(base_size, cfg: dict) -> Image.Image:
    w, h = base_size
    logo = load_logo_base(cfg)

    angle = float(cfg.get("angle", 0))
    if angle % 360 != 0:
        logo = logo.rotate(
            -angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    opacity = clamp_float(cfg.get("opacity", 0.85), 0.0, 1.0)
    logo = apply_opacity(logo, opacity)

    # 핵심: 단일 로고는 이미지 높이 기준 비율로 크기 계산
    size_ratio = clamp_float(
        cfg.get("box_height_ratio", cfg.get("box_width_ratio", 0.12)),
        0.01,
        1.0,
    )

    margin_x_ratio = clamp_float(cfg.get("margin_x_ratio", 0.03), 0.0, 1.0)
    margin_y_ratio = clamp_float(cfg.get("margin_y_ratio", 0.03), 0.0, 1.0)

    margin_x = int(w * margin_x_ratio)
    margin_y = int(h * margin_y_ratio)

    available_w = max(1, w - margin_x * 2)
    available_h = max(1, h - margin_y * 2)

    target_h = max(1, int(h * size_ratio))

    resize_ratio = min(
        target_h / logo.height,
        available_w / logo.width,
        available_h / logo.height,
    )

    new_w = max(1, int(round(logo.width * resize_ratio)))
    new_h = max(1, int(round(logo.height * resize_ratio)))
    logo = logo.resize((new_w, new_h), Image.Resampling.LANCZOS)

    position = (cfg.get("position") or "top_right").strip().lower()
    offset_x = clamp_int(cfg.get("offset_x", 0), -10000, 10000)
    offset_y = clamp_int(cfg.get("offset_y", 0), -10000, 10000)

    if position == "top_left":
        x = margin_x
        y = margin_y
    elif position == "top_right":
        x = w - new_w - margin_x
        y = margin_y
    elif position == "bottom_left":
        x = margin_x
        y = h - new_h - margin_y
    elif position == "bottom_right":
        x = w - new_w - margin_x
        y = h - new_h - margin_y
    elif position == "center":
        x = (w - new_w) // 2
        y = (h - new_h) // 2
    else:
        x = w - new_w - margin_x
        y = margin_y

    x += offset_x
    y += offset_y

    overlay = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    overlay.alpha_composite(logo, (x, y))
    return overlay


def normalize_output_format(original_format: Optional[str], requested: Optional[str]) -> str:
    if requested:
        fmt = requested.lower()
    else:
        fmt = (original_format or "").lower()

    if fmt in ("jpg", "jpeg", "jpe"):
        return "jpeg"
    if fmt == "png":
        return "png"
    if fmt == "webp":
        return "webp"
    return "jpeg"


def process_image(
    raw: bytes,
    preset_name: str,
    text: Optional[str],
    quality: int,
    output_format: Optional[str],
):
    validate_quality(quality)

    if not raw:
        raise HTTPException(status_code=400, detail="empty file")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="file too large")

    try:
        opened = Image.open(io.BytesIO(raw))
        original_format = opened.format
        original_exif = opened.info.get("exif")
        original_icc = opened.info.get("icc_profile")
        img = ImageOps.exif_transpose(opened).convert("RGBA")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="invalid image file")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"failed to read image: {e}")

    preset = get_preset(preset_name)
    preset_type = (preset.get("type") or "").strip().lower()

    if preset_type == "text":
        tile = create_text_tile(preset, text)
        overlay = build_overlay(img.size, tile, preset)

    elif preset_type == "image":
        image_mode = (preset.get("mode") or "tile").strip().lower()

        if image_mode == "single":
            overlay = build_single_logo_overlay(img.size, preset)
        else:
            tile = create_image_tile(preset)
            overlay = build_overlay(img.size, tile, preset)

    else:
        raise HTTPException(status_code=400, detail=f"unsupported preset type: {preset_type}")

    composited = Image.alpha_composite(img, overlay)

    fmt = normalize_output_format(original_format, output_format)
    out = io.BytesIO()

    save_kwargs = {}
    if original_exif:
        save_kwargs["exif"] = original_exif
    if original_icc:
        save_kwargs["icc_profile"] = original_icc

    if fmt == "png":
        media_type = "image/png"
        ext = "png"
        composited.save(out, format="PNG", optimize=True, **save_kwargs)
    elif fmt == "webp":
        media_type = "image/webp"
        ext = "webp"
        composited.convert("RGB").save(
            out,
            format="WEBP",
            quality=quality,
            method=6,
            **save_kwargs,
        )
    else:
        media_type = "image/jpeg"
        ext = "jpg"
        composited.convert("RGB").save(
            out,
            format="JPEG",
            quality=quality,
            optimize=True,
            **save_kwargs,
        )

    out.seek(0)
    return out, media_type, ext


@app.get("/health")
def health():
    presets = load_presets()
    return {
        "status": "ok",
        "presets": list(presets.keys()),
        "remote_host_restriction": sorted(ALLOWED_REMOTE_HOSTS),
    }


@app.get("/v1/presets")
def get_presets():
    presets = load_presets()
    return {"presets": list(presets.keys())}


@app.post("/v1/images/watermark")
async def watermark(
    file: UploadFile = File(...),
    preset: str = Form(...),
    text: Optional[str] = Form(None),
    quality: int = Form(92),
    output_format: Optional[Literal["jpeg", "png", "webp"]] = Form(None),
):
    raw = await file.read()
    out, media_type, ext = process_image(
        raw=raw,
        preset_name=preset,
        text=text,
        quality=quality,
        output_format=output_format,
    )

    filename = (file.filename or "image").rsplit(".", 1)[0]
    headers = {
        "Content-Disposition": f'inline; filename="{filename}_watermarked.{ext}"'
    }
    return StreamingResponse(out, media_type=media_type, headers=headers)


@app.post("/v1/images/watermark-url")
async def watermark_url(payload: WatermarkUrlRequest):
    ensure_allowed_remote_host(str(payload.image_url))

    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(str(payload.image_url))
            resp.raise_for_status()
            raw = resp.content
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"failed to fetch remote image: {e}")

    out, media_type, ext = process_image(
        raw=raw,
        preset_name=payload.preset,
        text=payload.text,
        quality=payload.quality,
        output_format=payload.output_format,
    )

    headers = {
        "Content-Disposition": f'inline; filename="remote_watermarked.{ext}"'
    }
    return StreamingResponse(out, media_type=media_type, headers=headers)
