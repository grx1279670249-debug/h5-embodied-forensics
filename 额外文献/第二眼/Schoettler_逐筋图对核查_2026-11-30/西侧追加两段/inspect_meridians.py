"""List dark vertical paint-line candidates in intact rows, in preview coordinates."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.signal import find_peaks

for name, rows in [("IMG_3367.jpg",[35,60,78,94,115,138,151,162,177,186,200,216,236]),
                   ("IMG_3368.jpg",[18,25,40,51,65,90,99,105,117])]:
    img=Image.open(Path(sys.argv[1])/name).convert("L")
    width, height=img.size
    a=np.array(img)
    print(name,width,height)
    for y in rows:
        sy=round(y*height/600); d=round(3*height/600)
        line=np.median(a[sy-d:sy+d+1],axis=0)
        line=np.convolve(line,np.ones(3)/3,mode="same")
        peaks,_=find_peaks(-line,distance=int(6*width/400),prominence=45)
        print(y,np.round(peaks*400/width,1).tolist())
