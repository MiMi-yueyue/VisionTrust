from PIL import Image, ImageDraw, ImageFont
import glob, os, tempfile
frames=['1','3','9.5','16.5','25.5','35','41','46','52']
base=os.path.join(os.path.dirname(__file__),'..','demo','qa_frames')
W,H=480,300
out=Image.new('RGB',(W*3,(H+28)*3),'#17292d')
d=ImageDraw.Draw(out)
try: f=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',17)
except Exception: f=ImageFont.load_default()
for i,t in enumerate(frames):
    im=Image.open(os.path.join(base,'f_'+t+'.png')).convert('RGB').resize((W,H))
    x=(i%3)*W; y=(i//3)*(H+28)
    out.paste(im,(x,y+28)); d.text((x+8,y+4),'t = '+t+' s',font=f,fill='#e6d6a5')
p=os.path.join(tempfile.gettempdir(),'visiontrust_contact.png'); out.save(p); print(p)
