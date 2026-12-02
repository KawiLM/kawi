"""Bangun aset logo Kawi (SVG + PNG).

Mark = aksara "Ka" (lengkung, batang, kaki) + satu partikel di atas tile gradient.
Wordmark diubah menjadi path dari Space Grotesk Bold (SIL OFL), jadi SVG tidak butuh font.
Pakai: pip install fonttools cairosvg pillow; python docs/brand/build.py --font SpaceGrotesk.ttf
"""
import argparse
from pathlib import Path

INK, GRAPHITE, STEEL, PAPER = "#0D1117", "#30363D", "#8B949E", "#F6F5F1"
GRAD_A, GRAD_B = "#7C3AED", "#2563EB"
PARTICLE = "#E9E4FF"
OUT = Path(__file__).parent / "assets"

DEFS = (
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    f'<stop offset="0" stop-color="{GRAD_A}"/><stop offset="1" stop-color="{GRAD_B}"/>'
    "</linearGradient></defs>"
)


def mark(glyph: str = "#FFFFFF", particle: str = PARTICLE, tile: bool = True) -> str:
    """Aksara Ka: lengkung ke atas, batang turun, kaki diagonal, satu partikel di kiri."""
    bg = '<rect width="64" height="64" rx="14" fill="url(#g)"/>' if tile else ""
    return (
        DEFS
        + bg
        + f'<g stroke="{glyph}" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21.6 29.4 C21.6 17.5 37.8 17.5 37.8 29.4 L37.8 47.2"/>'
        '<path d="M37.8 36.6 L47.2 46.6"/>'
        "</g>"
        + f'<circle cx="16.4" cy="38" r="2.1" fill="{particle}"/>'
    )


def mark_gradient() -> str:
    """Mark monokrom versi gradient (untuk latar terang tanpa tile)."""
    return (
        DEFS
        + '<g stroke="url(#g)" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21.6 29.4 C21.6 17.5 37.8 17.5 37.8 29.4 L37.8 47.2"/>'
        '<path d="M37.8 36.6 L47.2 46.6"/>'
        "</g>"
        + f'<circle cx="16.4" cy="38" r="2.1" fill="{GRAD_A}"/>'
    )


def wordmark_path(font_path: str, text: str = "kawi", size: float = 50) -> tuple[str, float]:
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    font = TTFont(font_path)
    if "fvar" in font:
        font = instantiateVariableFont(font, {"wght": 700})
    gs, cmap, hmtx = font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    scale = size / font["head"].unitsPerEm
    x, parts = 0.0, []
    tracking = -0.02 * font["head"].unitsPerEm
    for ch in text:
        name = cmap[ord(ch)]
        pen = SVGPathPen(gs)
        gs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, x * scale, 0)))
        parts.append(pen.getCommands())
        x += hmtx[name][0] + tracking
    return " ".join(parts), (x - tracking) * scale


def svg(w: float, h: float, body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} {h:.1f}" width="{w:.0f}" height="{h:.0f}">{body}</svg>\n'


def lockup(word: str, ww: float, fg: str, bg: str | None) -> str:
    # mark 64 unit, celah 7, baseline wordmark y=51.25
    w, h = 64 + 7 + ww + 10, 64
    back = f'<rect width="{w:.1f}" height="{h}" fill="{bg}"/>' if bg else ""
    return svg(w, h, back + mark() + f'<path transform="translate(71 51.25)" d="{word}" fill="{fg}"/>')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    word, ww = wordmark_path(a.font)
    files = {
        "kawi-mark.svg": svg(64, 64, mark()),
        "kawi-mark-light.svg": svg(64, 64, mark_gradient()),
        "kawi-mark-mono.svg": svg(64, 64, mark(INK, INK, tile=False)),
        "kawi-logo-dark.svg": lockup(word, ww, PAPER, INK),
        "kawi-logo-light.svg": lockup(word, ww, INK, PAPER),
        "kawi-logo-transparent.svg": lockup(word, ww, INK, None),
    }
    for name, content in files.items():
        (OUT / name).write_text(content)
    import cairosvg

    cairosvg.svg2png(url=str(OUT / "kawi-mark.svg"), write_to=str(OUT / "kawi-mark-512.png"), output_width=512)
    cairosvg.svg2png(url=str(OUT / "kawi-logo-dark.svg"), write_to=str(OUT / "kawi-logo-dark.png"), output_width=1200)
    print("ok", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
