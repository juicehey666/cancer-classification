#!/usr/bin/env python3
"""Render beautify_academic_v3 SVG slides to 2x Retina PNG previews with inlined local images."""
import base64
import re
import sys
from ctypes import CDLL, POINTER, Structure, byref, c_char_p, c_double, c_int, c_void_p
from pathlib import Path


class Rectangle(Structure):
    _fields_ = [(name, c_double) for name in ("x", "y", "width", "height")]


def render_svg(svg_path: Path, png_path: Path, width: int = 2560, height: int = 1440) -> None:
    rsvg = CDLL("librsvg-2.so.2")
    cairo = CDLL("libcairo.so.2")
    rsvg.rsvg_handle_new_from_data.argtypes = [c_char_p, c_int, POINTER(c_void_p)]
    rsvg.rsvg_handle_new_from_data.restype = c_void_p
    rsvg.rsvg_handle_render_document.argtypes = [c_void_p, c_void_p, POINTER(Rectangle), POINTER(c_void_p)]
    rsvg.rsvg_handle_render_document.restype = c_int
    cairo.cairo_image_surface_create.argtypes = [c_int, c_int, c_int]
    cairo.cairo_image_surface_create.restype = c_void_p
    cairo.cairo_create.argtypes = [c_void_p]
    cairo.cairo_create.restype = c_void_p
    cairo.cairo_surface_write_to_png.argtypes = [c_void_p, c_char_p]
    cairo.cairo_surface_write_to_png.restype = c_int

    svg_text = svg_path.read_text(encoding="utf-8")

    def inline_img(match):
        attr, rel = match.group(1), match.group(2)
        img_path = (svg_path.parent / rel).resolve()
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f'{attr}="data:{mime};base64,{b64}"'

    svg_inlined = re.sub(r'((?:xlink:)?href)="(\.\./images/[^"]+)"', inline_img, svg_text).encode("utf-8")
    handle = rsvg.rsvg_handle_new_from_data(svg_inlined, len(svg_inlined), None)
    assert handle, f"Failed to parse SVG: {svg_path}"
    surface = cairo.cairo_image_surface_create(0, width, height)
    ctx = cairo.cairo_create(surface)
    assert rsvg.rsvg_handle_render_document(handle, ctx, byref(Rectangle(0, 0, float(width), float(height))), None)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    assert cairo.cairo_surface_write_to_png(surface, bytes(png_path)) == 0


if __name__ == "__main__":
    proj = Path(__file__).resolve().parent
    targets = sys.argv[1:] or sorted(p.name for p in (proj / "svg_output").glob("slide_*.svg"))
    for name in targets:
        svg_p = proj / "svg_output" / (name if name.endswith(".svg") else f"{name}.svg")
        png_p = proj / "preview" / f"{svg_p.stem}.png"
        render_svg(svg_p, png_p)
        print(f"Rendered {png_p}")
