"""Place the source next to renders of the exported GLB."""
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont, ImageOps

root = Path(sys.argv[1])
subject = sys.argv[2]
res = sys.argv[3]
directory = root / f"{subject}-{res}-views"
source_root = root.parent / "ashwatch_arsenal_v2" / "reference"
original = source_root / f"{subject}-front.png"
files = [(original,"Ideogram reference")]
files.extend((view,f"Mesh view {i+1}") for i,view in enumerate(sorted(directory.glob("view-*.png"))))
if len(files)!=6:
    raise ValueError("Expected the reference and five inspected mesh renders")
size=500
result=Image.new("RGB",(3*size,2*(size+36)),"#414447")
draw=ImageDraw.Draw(result)
try:
    font=ImageFont.truetype("DejaVuSans.ttf",20)
except OSError:
    font=ImageFont.load_default()
for i,(file,label) in enumerate(files):
    row,col=divmod(i,3)
    img=Image.open(file).convert("RGBA")
    img=ImageOps.contain(img,(size-18,size-18),Image.Resampling.LANCZOS)
    x=col*size+(size-img.width)//2
    y=row*(size+36)+32+(size-img.height)//2
    result.paste(img,(x,y),img)
    draw.text((col*size+12,row*(size+36)+8),label,fill="#f7f6f0",font=font)
result.save(root/f"{subject}-{res}-review.webp",quality=94)
