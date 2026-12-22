# -*- coding: utf-8 -*-
from PIL import Image, ImageDraw, ImageFont
import os
here=os.path.dirname(__file__)
repo=os.path.abspath(os.path.join(here,'..','..','visiontrust'))
a=Image.open(os.path.join(repo,'docs','assets','ui-supported.png')).convert('RGB')
b=Image.open(os.path.join(repo,'docs','assets','ui-blocked.png')).convert('RGB')
box=(1186,64,1572,1000)
a=a.crop(box); b=b.crop(box)
W=2*a.width+3*20
H=a.height+78
out=Image.new('RGB',(W,H),'#f4f0e7')
out.paste(a,(20,62)); out.paste(b,(a.width+40,62))
d=ImageDraw.Draw(out)
try:
    f=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',23)
    fs=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',15)
except Exception:
    f=fs=ImageFont.load_default()
d.text((22,12),'A  一致声明 → 证据支持',font=f,fill='#1e6e51')
d.text((a.width+42,12),'B  越界声明 → 已拦截',font=f,fill='#b64f37')
# thin frame around each panel
d.rectangle((19,61,20+a.width,61+a.height),outline='#d9d1c0',width=1)
d.rectangle((a.width+39,61,40+a.width*2,61+a.height),outline='#d9d1c0',width=1)
out=out.crop((0,0,out.width,603))
import tempfile, shutil
tmp=os.path.join(tempfile.gettempdir(),'visiontrust_fig5.png')
out.save(tmp)
print(tmp, out.size)
