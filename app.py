"""Local FastAPI application. One active image, tensors retained in RAM."""
import io, os, threading, uuid
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from engine import Engine
from catalog import groups, find, VIEWS
from teaching import view_guide
from visuals import render, features, ranked, array

ROOT=Path(__file__).resolve().parent
app=FastAPI(title='ViT Explorer',docs_url='/docs')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
LOCK=threading.RLock(); engine=None; active=None
Image.MAX_IMAGE_PIXELS=30_000_000

def get_engine():
    global engine
    if engine is None:engine=Engine()
    return engine

def get_active(session):
    if active is None or active['id']!=session:raise HTTPException(409,'Select and run an image first, or refresh after changing images.')
    return active

def local_images():
    return sorted(p.name for p in (ROOT/'images').iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.bmp'))

@app.get('/')
def home():return FileResponse(ROOT/'static/index.html')

@app.get('/api/catalog')
def catalog():
    return {'sections':[{'id':i,'name':'Initial' if i==0 else 'Final' if i==13 else f'Block {i}','groups':[{'name':n,'ops':[dict(o, view_guides={v:view_guide(o,v) for v,_ in VIEWS[o['kind']]}) for o in ops]} for n,ops in groups(i)]} for i in range(14)],'views':VIEWS,'images':local_images()}

def run_image(data,name):
    global active
    if len(data)>20*1024*1024:raise HTTPException(413,'Maximum file size: 20 MB.')
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width*im.height>30_000_000:raise ValueError('Image too large')
            image=ImageOps.exif_transpose(im).convert('RGB')
    except Exception as exc:raise HTTPException(400,f'Invalid image: {exc}')
    with LOCK:
        try:
            e=get_engine(); stages,rgb,checks=e.run(image)
        except Exception as exc:raise HTTPException(500,f'{type(exc).__name__}: {exc}')
        buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG')
        active={'id':uuid.uuid4().hex,'stages':stages,'rgb':rgb,'png':buf.getvalue(),'labels':e.labels,'checks':checks}
        p=stages[-1]['probabilities'][0]; vals,ids=p.topk(5)
        return {'session':active['id'],'name':name,'device':str(e.device),'transformers':e.version,'predictions':[{'id':int(i),'label':e.labels[int(i)],'p':float(v)} for v,i in zip(vals,ids)],'checks':checks}

@app.post('/api/run/upload')
def upload(file:UploadFile=File(...)):
    return run_image(file.file.read(20*1024*1024+1),file.filename or 'Uploaded image')

@app.post('/api/run/local')
def local(name:str):
    if name not in local_images():raise HTTPException(404,'Image not in local images folder.')
    return run_image((ROOT/'images'/name).read_bytes(),name)

@app.get('/api/image')
def image(session:str):
    with LOCK:return Response(get_active(session)['png'],media_type='image/png')

def stage_info(session,section,key):
    a=get_active(session)
    try:m=find(section,key);t=a['stages'][section][key]
    except (KeyError,IndexError):raise HTTPException(404,'Unknown stage')
    return a,m,t

def global_rank(x):
    if len(x)==197:x=x[1:]
    v=np.sqrt(np.mean(x*x,axis=0))
    return [{'id':int(i),'value':float(v[i])} for i in np.argsort(-v)[:12]]

@app.get('/api/info')
def info(session:str,section:int=Query(ge=0,le=13),key:str='',head:int=Query(0,ge=0,le=11),token:int=Query(1,ge=0,le=196),view:str=''):
    with LOCK:
        a,m,t=stage_info(session,section,key); kind=m['kind']; out={'shape':list(t.shape),'dtype':str(t.dtype),'ranked':[],'feature_count':0}
        if kind in ('tokens','heads','norm','residual','mlp','conv','position'):
            x=features(t,kind,head);out.update(ranked=global_rank(x) if view=='channel' else ranked(x,token),feature_count=x.shape[-1])
        if kind=='filters':
            x=features(a['stages'][0]['conv_grid'],'conv',0);out.update(ranked=global_rank(x),feature_count=768)
        v=array(t);out['stats']={'min':float(v.min()),'max':float(v.max()),'mean':float(v.mean()),'std':float(v.std()),'p98_absolute':float(np.percentile(np.abs(v),98)),'elements':int(v.size)}
        return out

@app.get('/api/plot')
def plot(session:str,section:int=Query(ge=0,le=13),key:str='',view:str='',head:int=Query(0,ge=0,le=11),token:int=Query(1,ge=0,le=196),feature:int=Query(0,ge=0,le=3071),percentile:float=Query(98,ge=50,le=100)):
    with LOCK:
        a,m,t=stage_info(session,section,key)
        if view not in dict(VIEWS[m['kind']]):raise HTTPException(400,'Unknown visualization')
        return Response(render(a['stages'],a['rgb'],a['labels'],section,key,view,head,token,feature,percentile),media_type='image/png',headers={'Cache-Control':'no-store'})

@app.get('/api/tensor')
def tensor(session:str,section:int=Query(ge=0,le=13),key:str=''):
    with LOCK:
        _,_,t=stage_info(session,section,key);b=io.BytesIO();np.save(b,t.numpy(),allow_pickle=False)
        return Response(b.getvalue(),media_type='application/octet-stream',headers={'Content-Disposition':f'attachment; filename="stage_{section}_{key}.npy"'})

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('VIT_PORT','8000')))
