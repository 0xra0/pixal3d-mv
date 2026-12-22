"""Bake metal, cloth and leather swatches into a common two-kilopixel atlas."""
import os
import subprocess

import bpy
import numpy as np


def store_png(directory, key, pixels, unpacked_rgb=False):
    h, w, _ = pixels.shape
    image = bpy.data.images.new(key,width=w,height=h,alpha=False)
    if unpacked_rgb:
        image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.ravel())
    path = directory/f"ashwatch_{key}.png"
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    return path


def surface_maps(directory, graph, surfaces):
    size = 2048
    palette = {name:divmod(i,3) for i,name in enumerate(surfaces)}
    seed = 810746 if directory.parent.name.endswith("cuirass") else 411666
    rng = np.random.default_rng(seed)
    base = np.ones((size,size,4),dtype=np.float32)
    orm = np.ones_like(base)
    height = np.ones_like(base)
    for name,(color,rough,metal) in surfaces.items():
        row,col = palette[name]
        x0,x1,y0,y1 = col*size//3,(col+1)*size//3,row*size//2,(row+1)*size//2
        s = np.s_[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1,x0:x1].astype(np.float32)
        noise = rng.standard_normal((y1-y0,x1-x0),dtype=np.float32)
        stain = sum(np.sin(f*xx+g*yy)*np.sin(g*xx-f*yy+.76)
                    for f,g in [(.0082,.013),(.0224,.032),(.015,.0054)]) / 3
        hammer = np.sin(.127*xx+.154*yy+2.7*stain)*np.sin(.143*xx-.096*yy+2.4*stain)
        if metal:
            band = np.sin(1.25*xx+.070*yy+3.6*stain) * np.sin(.013*yy+.94*stain)
            pits = np.minimum(np.power(hammer+1,12)/4096,.5)
            relief = .024*hammer + .011*band-.044*pits + noise*.005
            surface = .94+.23*stain+.07*hammer+.08*band-.21*pits
            roughness = rough+.12*stain-.052*band+.024*noise
        elif name == "woven indigo":
            weave=np.sin(1.67*xx+2.3*stain)*np.sin(1.56*yy+1.9*stain)
            relief=.04*weave+.015*noise+.012*hammer
            surface=.96+.20*stain+.12*weave+.030*noise
            roughness=rough+.031*weave+.031*stain
        else:
            grain=np.sin(.64*xx+.52*yy+4.1*hammer)*np.sin(.33*xx-.47*yy+2.4*stain)
            relief=.023*grain+.025*hammer+.015*noise
            surface=.9+.27*stain+.11*grain+.060*noise
            roughness=rough+.11*stain+.032*grain
        base[s][:,:,:3] = np.clip(surface[:,:,None]*np.array(color)[None,None,:],0,1)
        orm[s][:,:,1] = np.clip(roughness,0,1)
        orm[s][:,:,2] = metal
        height[s][:,:,:3] = np.clip(.5+relief[:,:,None],0,1)
    source=store_png(directory,"height",height,True)
    images={"basecolor":store_png(directory,"basecolor",base),
            "metalrough":store_png(directory,"metalrough",orm,True)}
    with (directory/"materialcraft-export.log").open("w") as log:
        subprocess.run(
            ["materialcraft-cli","export",str(graph),str(directory),"--profile","maps",
             "--normal-format","opengl","--depth","8","--size",str(size),"--input",f"height={source}"],
            check=True, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ,"MATERIALCRAFT_NO_PREFS":"1","MATERIALCRAFT_COMPUTE":"cpu"})
    normal, = directory.glob("*normal*.png")
    images["normal"]=normal
    return images,palette
