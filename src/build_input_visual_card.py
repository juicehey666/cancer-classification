#!/usr/bin/env python3
"""
Generate a standalone publication-grade vertical visualization card
(`docs/figures_r6_v2/input_physics_visual_left.png` & `.svg`) designed to sit
immediately to the left of `fig2_r6_architecture.png` ("输入与物理保真").

Matches the exact 86 mm height, rounded-card geometry, typography (Noto Sans CJK SC),
and color palette of `fig2_r6_architecture.svg` without modifying any existing deliverables.
"""

import base64
import io
from pathlib import Path

import cairosvg
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "datasetA_train" / "images"
OUT_DIR = ROOT / "docs" / "figures_r6_v2"


def pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_rgb(name: str) -> Image.Image:
    return Image.open(IMG_DIR / name).convert("RGB")


def prepare_assets():
    # Tier 1: Three authentic full-frame multi-vendor / multi-resolution Dataset A images
    im_768 = load_rgb("benign (105).Jpg")       # 768x576 (4:3, classic gray LUT)
    im_1024 = load_rgb("benign (126).Jpg")      # 1024x768 (4:3, blue-tinted LUT)
    im_1552 = load_rgb("malignant (131).Jpg")   # 1552x873 (16:9, dark LUT + textbook shadow)

    # Gentle display lift on dark thumbnails so tissue structure reads crisply on projectors
    t1_768 = im_768.resize((384, 288), Image.Resampling.LANCZOS)
    t1_1024 = ImageEnhance.Brightness(
        ImageEnhance.Contrast(im_1024).enhance(1.12)
    ).enhance(1.16).resize((384, 288), Image.Resampling.LANCZOS)
    t1_1552 = ImageEnhance.Brightness(
        ImageEnhance.Contrast(im_1552).enhance(1.08)
    ).enhance(1.08).resize((448, 252), Image.Resampling.LANCZOS)

    # Tier 2 & 3 specimen: clean 632x632 B-mode acoustic window from malignant (131).Jpg
    # Captures top skin line, centered vertical malignant nodule, and full posterior acoustic shadow
    sq_raw = im_1552.crop((360, 135, 992, 767))  # 632x632
    sq_clean = ImageEnhance.Brightness(
        ImageEnhance.Contrast(sq_raw).enhance(1.14)
    ).enhance(1.08)
    sq_orig = sq_clean.resize((320, 320), Image.Resampling.LANCZOS)
    sq_hflip = sq_orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    sq_vflip = sq_orig.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    # Counter-clockwise 90 deg: skin moves to left edge, acoustic shadow points rightward ->
    sq_rot90 = sq_orig.transpose(Image.Transpose.ROTATE_90)

    return {
        "t1_768": pil_to_data_uri(t1_768),
        "t1_1024": pil_to_data_uri(t1_1024),
        "t1_1552": pil_to_data_uri(t1_1552),
        "sq_orig": pil_to_data_uri(sq_orig),
        "sq_hflip": pil_to_data_uri(sq_hflip),
        "sq_vflip": pil_to_data_uri(sq_vflip),
        "sq_rot90": pil_to_data_uri(sq_rot90),
    }


def build_svg(assets: dict) -> str:
    # Exact height 86mm matching fig2_r6_architecture.svg (viewBox="0 0 192 86")
    # Pure SVG vector checkmark & cross icons avoid any font missing-glyph issues.
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="56mm" height="86mm" viewBox="0 0 56 86">
  <defs>
    <!-- Crisp clip paths for rounded image thumbnails -->
    <clipPath id="clipT1A"><rect x="4.8" y="15.0" width="13.8" height="10.35" rx="0.9"/></clipPath>
    <clipPath id="clipT1B"><rect x="19.6" y="15.0" width="13.8" height="10.35" rx="0.9"/></clipPath>
    <clipPath id="clipT1C"><rect x="34.4" y="16.05" width="16.8" height="9.30" rx="0.9"/></clipPath>

    <clipPath id="clipT2A"><rect x="5.2" y="38.2" width="14.2" height="13.0" rx="1.0"/></clipPath>
    <clipPath id="clipT2B"><rect x="20.9" y="38.2" width="14.2" height="13.0" rx="1.0"/></clipPath>
    <clipPath id="clipT2C"><rect x="36.6" y="38.2" width="14.2" height="13.0" rx="1.0"/></clipPath>

    <!-- TTA cascade clip paths (Left: Original 704 -> 640 -> 576; Right: H-Flip 704 -> 640 -> 576) -->
    <clipPath id="clipL704"><rect x="5.2" y="64.0" width="10.8" height="10.8" rx="0.8"/></clipPath>
    <clipPath id="clipL640"><rect x="9.6" y="65.7" width="9.8" height="9.8" rx="0.8"/></clipPath>
    <clipPath id="clipL576"><rect x="14.0" y="67.4" width="8.8" height="8.8" rx="0.8"/></clipPath>

    <clipPath id="clipR704"><rect x="33.2" y="64.0" width="10.8" height="10.8" rx="0.8"/></clipPath>
    <clipPath id="clipR640"><rect x="37.6" y="65.7" width="9.8" height="9.8" rx="0.8"/></clipPath>
    <clipPath id="clipR576"><rect x="42.0" y="67.4" width="8.8" height="8.8" rx="0.8"/></clipPath>

    <!-- Arrowhead markers -->
    <marker id="arrTeal" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="3.5" markerHeight="3.5" orient="auto">
      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill="#2DD4BF"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="3.5" markerHeight="3.5" orient="auto">
      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill="#F87171"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="3.5" markerHeight="3.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill="#1D4ED8"/>
    </marker>
  </defs>

  <!-- Outer White Frame (identical y=0.4..85.6 to fig2_r6_architecture.svg) -->
  <rect x="0.4" y="0.4" width="55.2" height="85.2" rx="2.5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.4"/>

  <!-- Inner Zone Panel (identical y=2.8..83.2 and fill/stroke to Zone 1) -->
  <rect x="2.0" y="2.8" width="52.0" height="80.4" rx="2.0" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.4"/>

  <!-- Panel Header (exact baseline y=7.8 & font-size=2.35 as fig2 Zone Headers) -->
  <text x="28.0" y="7.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.35" font-weight="700" fill="#1E293B">输入样本与物理保真可视化</text>

  <!-- ==================== TIER 1: MULTI-RESOLUTION ORIGINALS ==================== -->
  <rect x="3.5" y="10.4" width="49.0" height="21.0" rx="1.5" fill="#FFFFFF" stroke="#475569" stroke-width="0.48"/>
  <text x="28.0" y="13.55" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.95" font-weight="700" fill="#0F172A">① 多分辨率 / 多机型乳腺 B 超原图</text>

  <!-- Thumb 1: 768x576 (4:3) -->
  <image href="{assets['t1_768']}" x="4.8" y="15.0" width="13.8" height="10.35" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipT1A)"/>
  <rect x="4.8" y="15.0" width="13.8" height="10.35" rx="0.9" fill="none" stroke="#64748B" stroke-width="0.45"/>
  <rect x="5.4" y="26.15" width="12.6" height="2.45" rx="0.6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.28"/>
  <text x="11.7" y="27.88" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.44" font-weight="700" fill="#334155">768×576 (4:3)</text>

  <!-- Thumb 2: 1024x768 (4:3 blue LUT) -->
  <image href="{assets['t1_1024']}" x="19.6" y="15.0" width="13.8" height="10.35" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipT1B)"/>
  <rect x="19.6" y="15.0" width="13.8" height="10.35" rx="0.9" fill="none" stroke="#64748B" stroke-width="0.45"/>
  <rect x="19.9" y="26.15" width="13.2" height="2.45" rx="0.6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.28"/>
  <text x="26.5" y="27.88" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.44" font-weight="700" fill="#334155">1024×768 (4:3)</text>

  <!-- Thumb 3: 1552x873 (16:9 wide LUT, featured specimen) -->
  <image href="{assets['t1_1552']}" x="34.4" y="16.05" width="16.8" height="9.30" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipT1C)"/>
  <rect x="34.4" y="16.05" width="16.8" height="9.30" rx="0.9" fill="none" stroke="#0F766E" stroke-width="0.55"/>
  <!-- Tiny '下方示例' tag -->
  <rect x="44.8" y="16.5" width="5.9" height="2.1" rx="0.45" fill="#0F766E" fill-opacity="0.92"/>
  <text x="47.75" y="18.02" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.30" font-weight="700" fill="#FFFFFF">下方示例</text>
  <rect x="35.6" y="26.15" width="14.4" height="2.45" rx="0.6" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="0.32"/>
  <text x="42.8" y="27.88" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.44" font-weight="700" fill="#0F766E">1552×873 (16:9)</text>

  <text x="28.0" y="30.45" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.42" fill="#64748B">涵盖 9 种分辨率 · 多厂牌灰阶与纵横比差异</text>

  <!-- ==================== TIER 2: PHYSICS-PRESERVING AUGMENTATION ==================== -->
  <rect x="3.5" y="33.2" width="49.0" height="24.5" rx="1.5" fill="#FFFFFF" stroke="#0F766E" stroke-width="0.52"/>
  <text x="28.0" y="36.5" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.95" font-weight="700" fill="#0F766E">② 物理保真增强（声影方向与纵横比约束）</text>

  <!-- Case A: Allowed Horizontal Flip -->
  <image href="{assets['sq_hflip']}" x="5.2" y="38.2" width="14.2" height="13.0" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipT2A)"/>
  <rect x="5.2" y="38.2" width="14.2" height="13.0" rx="1.0" fill="none" stroke="#0F766E" stroke-width="0.68"/>
  <!-- Top check badge with pure SVG vector checkmark -->
  <rect x="5.7" y="38.7" width="5.3" height="2.35" rx="0.5" fill="#0F766E" fill-opacity="0.93"/>
  <path d="M 6.35 39.88 L 6.85 40.38 L 7.70 39.32" fill="none" stroke="#FFFFFF" stroke-width="0.40" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="9.35" y="40.38" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.42" font-weight="700" fill="#FFFFFF">允许</text>
  <!-- Acoustic shadow downward arrow + dark pill label -->
  <line x1="17.2" y1="44.8" x2="17.2" y2="50.1" stroke="#2DD4BF" stroke-width="0.68" marker-end="url(#arrTeal)"/>
  <rect x="11.0" y="48.35" width="4.85" height="2.05" rx="0.45" fill="#0F172A" fill-opacity="0.72"/>
  <text x="13.42" y="49.85" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.32" font-weight="700" fill="#5EEAD4">声影↓</text>
  <!-- Caption A -->
  <text x="12.3" y="53.5" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#0F766E">水平翻转 / 微调</text>
  <text x="12.3" y="56.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.38" fill="#334155">声影向下 · 纵横比守恒</text>

  <!-- Case B: Forbidden Vertical Flip -->
  <image href="{assets['sq_vflip']}" x="20.9" y="38.2" width="14.2" height="13.0" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipT2B)"/>
  <rect x="20.9" y="38.2" width="14.2" height="13.0" rx="1.0" fill="#991B1B" fill-opacity="0.08" stroke="#B91C1C" stroke-width="0.68"/>
  <!-- Top forbidden badge with pure SVG vector cross -->
  <rect x="21.4" y="38.7" width="5.3" height="2.35" rx="0.5" fill="#B91C1C" fill-opacity="0.93"/>
  <path d="M 22.12 39.38 L 23.08 40.34 M 23.08 39.38 L 22.12 40.34" fill="none" stroke="#FFFFFF" stroke-width="0.38" stroke-linecap="round"/>
  <text x="25.05" y="40.38" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.42" font-weight="700" fill="#FFFFFF">禁止</text>
  <!-- Upward inverted shadow arrow + dark pill label -->
  <line x1="33.0" y1="45.0" x2="33.0" y2="39.5" stroke="#F87171" stroke-width="0.68" marker-end="url(#arrRed)"/>
  <rect x="26.85" y="40.55" width="4.85" height="2.05" rx="0.45" fill="#0F172A" fill-opacity="0.72"/>
  <text x="29.27" y="42.05" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.32" font-weight="700" fill="#FCA5A5">声影↑</text>
  <!-- Caption B -->
  <text x="28.0" y="53.5" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#B91C1C">垂直翻转</text>
  <text x="28.0" y="56.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.38" fill="#7F1D1D">声影倒置违背物理</text>

  <!-- Case C: Forbidden 90 deg Rotation -->
  <image href="{assets['sq_rot90']}" x="36.6" y="38.2" width="14.2" height="13.0" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipT2C)"/>
  <rect x="36.6" y="38.2" width="14.2" height="13.0" rx="1.0" fill="#991B1B" fill-opacity="0.08" stroke="#B91C1C" stroke-width="0.68"/>
  <!-- Top forbidden badge with pure SVG vector cross -->
  <rect x="37.1" y="38.7" width="5.3" height="2.35" rx="0.5" fill="#B91C1C" fill-opacity="0.93"/>
  <path d="M 37.82 39.38 L 38.78 40.34 M 38.78 39.38 L 37.82 40.34" fill="none" stroke="#FFFFFF" stroke-width="0.38" stroke-linecap="round"/>
  <text x="40.75" y="40.38" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.42" font-weight="700" fill="#FFFFFF">禁止</text>
  <!-- Sideways shadow arrow + dark pill label -->
  <line x1="43.3" y1="48.9" x2="49.5" y2="48.9" stroke="#F87171" stroke-width="0.68" marker-end="url(#arrRed)"/>
  <rect x="43.1" y="45.8" width="6.4" height="2.05" rx="0.45" fill="#0F172A" fill-opacity="0.72"/>
  <text x="46.3" y="47.3" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.30" font-weight="700" fill="#FCA5A5">横向失真</text>
  <!-- Caption C -->
  <text x="43.7" y="53.5" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#B91C1C">90° 旋转</text>
  <text x="43.7" y="56.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.38" fill="#7F1D1D">纵横比破坏判别依据</text>

  <!-- ==================== TIER 3: 6-VIEW MULTI-SCALE TTA ==================== -->
  <rect x="3.5" y="59.5" width="49.0" height="22.1" rx="1.5" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="0.52"/>
  <text x="28.0" y="62.65" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.95" font-weight="700" fill="#1D4ED8">③ 6 视角多尺度 TTA / 流（3 尺度 × 镜像）</text>

  <!-- Left Cascade: Original 704 -> 640 -> 576 -->
  <image href="{assets['sq_orig']}" x="5.2" y="64.0" width="10.8" height="10.8" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipL704)"/>
  <rect x="5.2" y="64.0" width="10.8" height="10.8" rx="0.8" fill="none" stroke="#1E3A8A" stroke-width="0.55"/>
  <rect x="5.45" y="64.25" width="3.8" height="1.8" rx="0.35" fill="#1E3A8A" fill-opacity="0.93"/>
  <text x="7.35" y="65.62" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.28" font-weight="700" fill="#FFFFFF">704</text>

  <image href="{assets['sq_orig']}" x="9.6" y="65.7" width="9.8" height="9.8" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipL640)"/>
  <rect x="9.6" y="65.7" width="9.8" height="9.8" rx="0.8" fill="none" stroke="#2563EB" stroke-width="0.55"/>
  <rect x="9.85" y="65.95" width="3.8" height="1.8" rx="0.35" fill="#2563EB" fill-opacity="0.93"/>
  <text x="11.75" y="67.32" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.28" font-weight="700" fill="#FFFFFF">640</text>

  <image href="{assets['sq_orig']}" x="14.0" y="67.4" width="8.8" height="8.8" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipL576)"/>
  <rect x="14.0" y="67.4" width="8.8" height="8.8" rx="0.8" fill="none" stroke="#0284C7" stroke-width="0.58"/>
  <rect x="14.25" y="67.65" width="3.8" height="1.8" rx="0.35" fill="#0284C7" fill-opacity="0.93"/>
  <text x="16.15" y="69.02" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.28" font-weight="700" fill="#FFFFFF">576</text>

  <text x="14.0" y="78.45" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.55" font-weight="700" fill="#1E3A8A">原图 × 3 尺度</text>

  <!-- Center Mirror Connector -->
  <line x1="25.0" y1="70.3" x2="31.0" y2="70.3" stroke="#1D4ED8" stroke-width="0.55" marker-start="url(#arrBlue)" marker-end="url(#arrBlue)"/>
  <rect x="24.5" y="71.6" width="7.0" height="2.4" rx="0.5" fill="#EFF6FF" stroke="#93C5FD" stroke-width="0.3"/>
  <text x="28.0" y="73.25" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.35" font-weight="700" fill="#1D4ED8">水平镜像</text>

  <!-- Right Cascade: Horizontally Flipped 704 -> 640 -> 576 -->
  <image href="{assets['sq_hflip']}" x="33.2" y="64.0" width="10.8" height="10.8" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipR704)"/>
  <rect x="33.2" y="64.0" width="10.8" height="10.8" rx="0.8" fill="none" stroke="#1E3A8A" stroke-width="0.55"/>
  <rect x="33.45" y="64.25" width="4.4" height="1.8" rx="0.35" fill="#1E3A8A" fill-opacity="0.93"/>
  <text x="35.65" y="65.62" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.25" font-weight="700" fill="#FFFFFF">704⇄</text>

  <image href="{assets['sq_hflip']}" x="37.6" y="65.7" width="9.8" height="9.8" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipR640)"/>
  <rect x="37.6" y="65.7" width="9.8" height="9.8" rx="0.8" fill="none" stroke="#2563EB" stroke-width="0.55"/>
  <rect x="37.85" y="65.95" width="4.4" height="1.8" rx="0.35" fill="#2563EB" fill-opacity="0.93"/>
  <text x="40.05" y="67.32" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.25" font-weight="700" fill="#FFFFFF">640⇄</text>

  <image href="{assets['sq_hflip']}" x="42.0" y="67.4" width="8.8" height="8.8" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipR576)"/>
  <rect x="42.0" y="67.4" width="8.8" height="8.8" rx="0.8" fill="none" stroke="#0284C7" stroke-width="0.58"/>
  <rect x="42.25" y="67.65" width="4.4" height="1.8" rx="0.35" fill="#0284C7" fill-opacity="0.93"/>
  <text x="44.45" y="69.02" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.25" font-weight="700" fill="#FFFFFF">576⇄</text>

  <text x="42.0" y="78.45" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.55" font-weight="700" fill="#1E3A8A">水平翻转 × 3 尺度</text>

  <!-- Summary caption at bottom -->
  <text x="28.0" y="80.6" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.38" fill="#475569">每流 6 视角独立估计流内认知方差 τ²(m) · 四流共 24 视角</text>
</svg>
"""


def main():
    assets = prepare_assets()
    svg_str = build_svg(assets)
    svg_path = OUT_DIR / "input_physics_visual_left.svg"
    png_path = OUT_DIR / "input_physics_visual_left.png"
    svg_path.write_text(svg_str, encoding="utf-8")

    cairosvg.svg2png(bytestring=svg_str.encode("utf-8"), write_to=str(png_path), output_height=2302)
    im = Image.open(png_path)
    print(f"[Saved] {svg_path}")
    print(f"[Saved] {png_path} ({im.size[0]}x{im.size[1]}, mode={im.mode})")


if __name__ == "__main__":
    main()
