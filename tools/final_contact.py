from PIL import Image, ImageDraw, ImageFont
import os, tempfile
frames=['1.8','8','15.6','25','33.6','39.8','46','52']
base=os.path.join(os.path.dirname(__file__),'..','demo','qa_final')
W,H=640,400
out=Image.new('RGB',(W*2,(H+28)*4),'#17292d'); d=ImageDraw.Draw(out)
try: f=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',17)
except Exception: f=ImageFont.load_default()
for i,t in enumerate(frames):
    im=Image.open(os.path.join(base,'f_'+t+'.png')).convert('RGB').resize((W,H))
    x=(i%2)*W; y=(i//2)*(H+28)
    out.paste(im,(x,y+28)); d.text((x+8,y+4),'t = '+t+' s',font=f,fill='#e6d6a5')
p=os.path.join(tempfile.gettempdir(),'visiontrust_final_contact.png'); out.save(p); print(p)
