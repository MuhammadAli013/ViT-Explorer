"""Offline smoke test. Synthetic tensors, not pretrained outputs."""
import io,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from PIL import Image
from fastapi.testclient import TestClient
import app as server
from catalog import groups,VIEWS
from visuals import bounds

torch.set_num_threads(1)
def fake_data():
    g=torch.Generator().manual_seed(9)
    def rand(*s):return torch.randn(*s,generator=g)
    tok=rand(1,197,768); patch=tok[:,1:]; hd=rand(1,12,197,64); att=rand(1,12,197,197); mlp=rand(1,197,3072)
    first={};mid={};last={}
    mapping={'pixels':rand(1,3,224,224),'patches':patch,'filters':rand(768,3,16,16),'conv':patch.transpose(1,2).reshape(1,768,14,14),'heads':hd,'attention':att,'mlp':mlp,'vector':tok[:,0],'classes':rand(1,1000)}
    for s,d in [(0,first),(1,mid),(13,last)]:
        for _,ops in groups(s):
            for o in ops:
                key=o['key'];v=mapping.get(o['kind'],tok)
                if key in ('patch_tokens','linear_patch_tokens'):v=patch
                if key=='cls_token':v=tok[:,:1]
                if key in ('attention_weights','attention_after_dropout','probabilities'):v=v.softmax(-1)
                d[key]=v
    rgb=np.array(Image.open(Path(__file__).resolve().parents[1]/'images/cat.jpg').resize((224,224)))
    return [first]+[mid]*12+[last],rgb
class FakeEngine:
    labels=[f'Class {i}' for i in range(1000)];device='cpu';version='synthetic test'
    def run(self,img):
        stages,rgb=fake_data();return stages,rgb,[dict(name='synthetic test only',passed=True,max_error=0)]
if __name__=='__main__':
    server.engine=FakeEngine();c=TestClient(server.app)
    assert len(c.get('/api/catalog').json()['sections'])==14
    assert c.get('/').status_code==200
    r=c.post('/api/run/local',params={'name':'cat.jpg'});assert r.status_code==200,r.text
    b=io.BytesIO();Image.new('RGB',(50,50)).save(b,format='PNG')
    r=c.post('/api/run/upload',files={'file':('test.png',b.getvalue(),'image/png')});assert r.status_code==200,r.text
    session=r.json()['session'];assert c.get('/api/image',params={'session':'invalid'}).status_code==409
    count=0
    # Test each visualization kind and all operation metadata. Other 11 blocks share code.
    seen=set()
    for s in [0,1,13]:
        for _,ops in groups(s):
            for o in ops:
                q=dict(session=session,section=s,key=o['key'],head=3,token=14,feature=7)
                r=c.get('/api/info',params=q);assert r.status_code==200,(o['key'],r.text)
                for view,_ in VIEWS[o['kind']]:
                    if (o['kind'],view) in seen:continue
                    r=c.get('/api/plot',params=dict(q,view=view));assert r.status_code==200,(o['key'],view,r.text[:200]);assert r.content.startswith(b'\x89PNG');count+=1;seen.add((o['kind'],view))
    r=c.get('/api/tensor',params=dict(session=session,section=12,key='attention_weights'));assert np.load(io.BytesIO(r.content)).shape==(1,12,197,197)
    lo,hi=bounds(np.r_[np.arange(100),1e9],98,True);assert lo==-hi and hi<100
    print(f'PASS: {count} distinct visualization types, metadata, local/upload, raw tensor and percentile clipping')
