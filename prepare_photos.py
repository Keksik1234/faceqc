import os
from PIL import Image,ImageFilter
os.makedirs('datasets/photos',exist_ok=True)
for name,im in [('Collins',Image.open('datasets/astronaut.png').crop((144,35,305,213)).resize((580,640))),('Hopper',Image.open('datasets/hopper.jpg').crop((65,25,445,450)).resize((580,640)))]:
 for ext in ['','_blur','_jpeg']:
    path='datasets/photos/'+name+ext+'.jpg'
    (im.filter(ImageFilter.GaussianBlur(6)) if ext=='_blur' else im).save(path,quality=3 if ext=='_jpeg' else 97)
