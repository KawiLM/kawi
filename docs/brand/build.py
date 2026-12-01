"""Bangun aset logo Lauca (SVG + PNG).

Wordmark diubah menjadi path dari Space Grotesk Bold (SIL OFL), jadi SVG tidak butuh font.
Pakai: pip install fonttools cairosvg pillow; python docs/brand/build.py --font SpaceGrotesk.ttf
"""
import argparse
from pathlib import Path

INK, GRAPHITE, STEEL, PAPER = "#0D1117", "#30363D", "#8B949E", "#F6F5F1"
ION, ION_LIGHT, AMBER = "#2F6BFF", "#6E9BFF", "#F5A524"
OUT = Path(__file__).parent / "assets"


def mark(trace: str, node: str, cursor: str, tile: str | None = None) -> str:
    """Huruf L dari jalur sirkuit: via di atas, belokan 90 derajat, berakhir di kursor."""
    bg = f'<rect width="64" height="64" rx="14" fill="{tile}"/>' if tile else ""
    return (
        bg
        + '<g transform="translate(1.5 4)">'
        + f'<path d="M20 20.5 V44 H36" fill="none" stroke="{trace}" stroke-width="6.5" '
        'stroke-linecap="butt" stroke-linejoin="miter"/>'
        + f'<circle cx="20" cy="15" r="5.25" fill="none" stroke="{node}" stroke-width="3.5"/>'
        + f'<rect x="40.5" y="31.25" width="6.5" height="16" fill="{cursor}"/>'
        + "</g>"
    )


def wordmark_path(font_path: str, text: str = "lauca", size: float = 50) -> tuple[str, float]:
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


def lockup(word: str, ww: float, fg: str, trace: str, node: str, cursor: str, bg: str | None) -> str:
    # mark 64 unit, celah 18, wordmark tinggi-x sejajar badan mark; baseline y=52
    w, h = 64 + 7 + ww + 10, 64
    back = f'<rect width="{w:.1f}" height="{h}" fill="{bg}"/>' if bg else ""
    return svg(w, h, back + mark(trace, node, cursor)
               + f'<path transform="translate(71 51.25)" d="{word}" fill="{fg}"/>')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    word, ww = wordmark_path(a.font)
    files = {
        "lauca-mark.svg": svg(64, 64, mark(ION, AMBER, AMBER, INK)),
        "lauca-mark-light.svg": svg(64, 64, mark(INK, ION, AMBER, PAPER)),
        "lauca-mark-mono.svg": svg(64, 64, mark(INK, INK, INK)),
        "lauca-logo-dark.svg": lockup(word, ww, PAPER, ION, AMBER, AMBER, INK),
        "lauca-logo-light.svg": lockup(word, ww, INK, ION, ION, AMBER, PAPER),
        "lauca-logo-transparent.svg": lockup(word, ww, INK, ION, ION, AMBER, None),
    }
    for name, content in files.items():
        (OUT / name).write_text(content)
    import cairosvg

    cairosvg.svg2png(url=str(OUT / "lauca-mark.svg"), write_to=str(OUT / "lauca-mark-512.png"), output_width=512)
    cairosvg.svg2png(url=str(OUT / "lauca-logo-dark.svg"), write_to=str(OUT / "lauca-logo-dark.png"), output_width=1200)
    print("ok", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
