"""Render lembar brand Lauca. Pakai: python docs/brand/sheet.py <folder-font> (Space Grotesk, Inter, JetBrains Mono)."""
import sys
FONTS = sys.argv[1] if len(sys.argv) > 1 else 'fonts'
from PIL import Image, ImageDraw, ImageFont
import cairosvg, io
A=__import__('os').path.dirname(__file__) + '/assets/'
def F(n,s,w):
    f=ImageFont.truetype(f'{FONTS}/{n}.ttf',s); f.set_variation_by_name(w); return f
INK,GR,ST,PA='#0D1117','#30363D','#8B949E','#F6F5F1'
W,H=2000,1300
im=Image.new('RGB',(W,H),PA); d=ImageDraw.Draw(im)
def svgimg(p,w):
    return Image.open(io.BytesIO(cairosvg.svg2png(url=A+p,output_width=w))).convert('RGBA')
# left dark panel
d.rectangle([0,0,1000,560],fill=INK)
lg=svgimg('lauca-logo-dark.svg',760); im.paste(lg,(120,140),lg)
d.text((120,420),"Engineering intelligence, built from first principles.",font=F('Inter',30,'Regular'),fill='#C9D1D9')
d.text((120,462),"Kecerdasan engineering, dibangun dari dasar.",font=F('Inter',30,'Regular'),fill=ST)
ll=svgimg('lauca-logo-light.svg',560); im.paste(ll,(1080,70),ll)
for i,(p,bg) in enumerate([('lauca-mark.svg',None),('lauca-mark-light.svg',None),('lauca-mark-mono.svg','#FFFFFF')]):
    x=1100+i*280; y=330
    if bg: d.rounded_rectangle([x,y,x+180,y+180],radius=40,fill=bg,outline='#D0D7DE',width=2)
    m=svgimg(p,180); im.paste(m,(x,y),m)
d.text((1100,530),"Mark: tile gelap  /  tile terang  /  satu warna",font=F('Inter',22,'Medium'),fill='#5B6570')
# palette
d.text((120,620),"Warna",font=F('SpaceGrotesk',40,'Bold'),fill=INK)
pal=[('Ink','#0D1117'),('Graphite','#30363D'),('Steel','#8B949E'),('Paper','#F6F5F1'),('Ion Blue','#2F6BFF'),('Solder Amber','#F5A524'),('Pass','#2EA043'),('Fail','#E5484D')]
for i,(n,c) in enumerate(pal):
    x=120+i*225; y=690
    d.rounded_rectangle([x,y,x+200,y+150],radius=16,fill=c,outline='#D0D7DE' if c=='#F6F5F1' else None,width=2)
    d.text((x,y+165),n,font=F('Inter',24,'SemiBold'),fill=INK)
    d.text((x,y+198),c,font=F('JetBrainsMono',22,'Regular'),fill='#5B6570')
# type
d.text((120,960),"Tipografi",font=F('SpaceGrotesk',40,'Bold'),fill=INK)
d.text((120,1030),"Space Grotesk",font=F('SpaceGrotesk',56,'Bold'),fill=INK)
d.text((120,1100),"Judul dan wordmark",font=F('Inter',24,'Regular'),fill='#5B6570')
d.text((760,1036),"Inter",font=F('Inter',52,'SemiBold'),fill=INK)
d.text((760,1100),"Teks isi, dokumentasi, UI",font=F('Inter',24,'Regular'),fill='#5B6570')
d.rounded_rectangle([1290,1010,1880,1180],radius=16,fill=INK)
mono=F('JetBrainsMono',26,'Regular')
d.text((1320,1030),"$ pytest -q tests/",font=mono,fill='#C9D1D9')
d.text((1320,1068),"................",font=mono,fill="#2EA043")
d.text((1320,1106),"48 passed in 3.21s",font=mono,fill="#2EA043")
d.text((1290,1195),"JetBrains Mono: kode dan terminal",font=F('Inter',24,'Regular'),fill='#5B6570')
im.save(A+'lauca-brand-sheet.png'); print('ok')
