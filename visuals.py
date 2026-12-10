"""Server-side plots. Percentile clipping changes display only, never model tensors."""
from io import BytesIO
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from catalog import find, VIEWS

def array(t): return t.detach().float().cpu().numpy()
def token_index(a, token): return token if len(a)==197 else max(0,token-1)
def features(t,kind,head):
    a=array(t)
    if kind=='conv': return a[0].reshape(768,196).T
    if kind=='heads':return a[0,head]
    return a[0]
def ranked(a,token):
    v=a[token_index(a,token)]
    return [{'id':int(i),'value':float(v[i])} for i in np.argsort(-np.abs(v))[:12]]
def patch_only(a):return a[1:] if len(a)==197 else a

def bounds(a,p,signed):
    if signed:
        v=float(np.percentile(np.abs(a),p)); return -max(v,1e-10),max(v,1e-10)
    return 0,max(float(np.percentile(a,p)),1e-10)

def figure(w=8,h=4):
    f=Figure(figsize=(w,h),layout='constrained',facecolor='white'); FigureCanvasAgg(f);return f

def encode(f):
    buf=BytesIO();f.savefig(buf,format='png',dpi=125); return buf.getvalue()

def grid(ax,n=14):
    ax.set_xticks(np.arange(-.5,n,1),minor=True);ax.set_yticks(np.arange(-.5,n,1),minor=True)
    ax.grid(which='minor',color='#ffffff',alpha=.45,linewidth=.45); ax.tick_params(which='both',bottom=False,left=False,labelbottom=False,labelleft=False)

def image_grid(ax,rgb,token):
    ax.imshow(rgb,extent=(-.5,13.5,13.5,-.5));grid(ax)
    if token>0:
        r,c=divmod(token-1,14);ax.add_patch(Rectangle((c-.5,r-.5),1,1,fill=False,edgecolor='#ffcc00',linewidth=2.2))
    ax.set_title('Actual model input • 14 × 14 patches',fontsize=10)

def heat(ax,a,p,signed,aspect='auto'):
    lo,hi=bounds(a,p,signed)
    cm=__import__('matplotlib').colormaps['RdBu_r' if signed else 'inferno'].copy()
    cm.set_over('#ef233c'); cm.set_under('#1439ad' if signed else '#100020')
    im=ax.imshow(a,cmap=cm,vmin=lo,vmax=hi,aspect=aspect,interpolation='nearest');return im

def spatial(a,rgb,token,p,signed,title,extra=''):
    f=figure(9.5,4.5); gs=f.add_gridspec(1,3,width_ratios=[1,1,.055]); ax=f.add_subplot(gs[0,0]); bx=f.add_subplot(gs[0,1]); cx=f.add_subplot(gs[0,2])
    image_grid(ax,rgb,token)
    a=np.asarray(a).reshape(14,14); im=heat(bx,a,p,signed,'equal');grid(bx);bx.set_title(title,fontsize=10)
    if token>0:
        r,c=divmod(token-1,14);bx.add_patch(Rectangle((c-.5,r-.5),1,1,fill=False,edgecolor='#00dbcd',linewidth=1.7))
    f.colorbar(im,cax=cx,extend='both' if signed else 'max',label=f'{p:g}th percentile scale')
    if extra:f.suptitle(extra,fontsize=10)
    return f

def matrix(a,p,signed,xlabel,ylabel,title):
    f=figure(9,4.8);ax=f.subplots();im=heat(ax,a,p,signed);ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
    f.colorbar(im,ax=ax,shrink=.9,extend='both' if signed else 'max',label=f'{p:g}th percentile scale');return f

def bars(v,ids,title,xlabel='Activation',labels=None):
    f=figure(8,4.4);ax=f.subplots(); names=[str(i) for i in ids] if labels is None else labels
    ax.barh(np.arange(len(v)),v,color=['#ba4b50' if x<0 else '#177b84' for x in v]);ax.set_yticks(np.arange(len(v)),names,fontsize=9);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel(xlabel);ax.grid(axis='x',alpha=.2);return f

def vector(v,title,p=98,clip=True,signed=True):
    f=figure(8,3.8);ax=f.subplots();lo,hi=bounds(v,p,signed); data=np.clip(v,lo,hi) if clip else v
    ax.plot(data,color='#177b84',lw=.7);ax.set(xlabel='Component / class index',title=title);ax.grid(alpha=.2)
    if clip:
        idx=np.flatnonzero(v>hi);ax.scatter(idx,data[idx],c='#ef233c',s=7,label='Above display limit')
        idx=np.flatnonzero(v<lo);ax.scatter(idx,data[idx],c='#1439ad',s=7)
    return f

def render(stages,rgb,labels,section,key,view,head,token,feature,p):
    meta=find(section,key);kind=meta['kind'];t=stages[section][key];a=array(t); signed=key not in ('attention_weights','attention_after_dropout','probabilities')
    title=meta['name']; f=None
    if view in ('energy','channel','activity','change'):token=0
    if kind in ('pixels','patches'):
        token=max(token,1);r,c=divmod(token-1,14); crop=rgb[r*16:(r+1)*16,c*16:(c+1)*16]; vals=array(stages[0]['pixel_values'])[0,:,r*16:(r+1)*16,c*16:(c+1)*16]
        if view=='matrix': f=matrix(a[0],p,True,'Flattened pixel (CHW)','Patch (0–195)',title)
        elif view=='rgb':
            f=figure(8,3.1);axs=f.subplots(1,3)
            for i,ax in enumerate(axs): im=heat(ax,vals[i],p,True,'equal');ax.set_title('RGB'[i]);f.colorbar(im,ax=ax,shrink=.7)
        else:
            f=figure(8,4.2);ax,bx=f.subplots(1,2);image_grid(ax,rgb,token);bx.imshow(crop,interpolation='nearest');bx.set_title(f'Patch {token-1} → token {token}');bx.set_xticks([]);bx.set_yticks([])
    elif kind=='filters':
        feature=max(0,min(767,feature)); w=a[feature]
        if view=='energy':f=spatial(array(stages[0]['conv_grid'])[0,feature],rgb,token,p,True,f'Filter {feature}: convolution response')
        else:
            f=figure(8,3.2);axs=f.subplots(1,3);lo,hi=bounds(w,p,True)
            for i,ax in enumerate(axs):
                im=heat(ax,w[i],p,True,'equal');im.set_clim(lo,hi);ax.set_title(f'Filter {feature} • '+ 'RGB'[i]);ax.axis('off')
            f.colorbar(im,ax=axs,shrink=.7,extend='both')
    elif kind=='attention':
        m=a[0,head];row=m[token];
        if view=='matrix':f=matrix(m,p,signed,'Key token (0 = CLS)','Query token (0 = CLS)',f'{title} • head {head+1}')
        elif view=='rank':
            ids=np.argsort(-row)[:12];f=bars(row[ids],ids,f'Query {token} • strongest keys','Score / weight', ['CLS (0)' if i==0 else f'Patch token {i}' for i in ids])
        else:f=spatial(row[1:],rgb,token,p,signed,f'Head {head+1} • query {token} → spatial keys',f'CLS key value (excluded from grid): {row[0]:.5g}')
    elif kind=='classes':
        v=a[0]
        if view=='vector':f=vector(v,title,p,signed=signed)
        else:
            ids=np.argsort(-v)[:10]; names=[f'{i} · {labels[i].split(",")[0]}' for i in ids];f=bars(v[ids],ids,title,'Probability' if key=='probabilities' else 'Logit',names)
    elif kind=='vector':
        v=a.reshape(-1)
        if view=='rank':ids=np.argsort(-np.abs(v))[:12];f=bars(v[ids],ids,title)
        else:f=vector(v,title,p)
    else:
        m=features(t,kind,head); idx=token_index(m,token); v=m[idx]; patches=patch_only(m)
        if view=='matrix':f=matrix(m,p,True,'Feature / neuron index','Token index' if len(m)==197 else 'Patch index',title)
        elif view=='rank':
            ids=np.argsort(-np.abs(v))[:12];f=bars(v[ids],ids,f'{title} • token {token}')
        elif view=='channel':f=spatial(patches[:,min(max(feature,0),m.shape[1]-1)],rgb,token,p,True,f'{title} • feature {feature}')
        elif view=='similarity':
            sim=(patches@v)/(np.linalg.norm(patches,axis=1)*np.linalg.norm(v)+1e-12);f=spatial(sim,rgb,token,p,True,'Cosine similarity to selected token')
        elif view=='activity':f=spatial((patches>0).mean(1),rgb,token,p,False,'Fraction of positive neurons per patch')
        elif view=='norm':
            prior={'norm1':'block_input','norm2':'residual1','final_norm':'encoder_output'}[key]; before=array(stages[section][prior])[0]
            f=figure(8,5);axs=f.subplots(2,1,sharex=True)
            for ax,fn,label in zip(axs,[np.mean,np.std],['Mean','Std (population)']):
                ax.plot(fn(before,axis=1),label='Before',alpha=.8);ax.plot(fn(m,axis=1),label='After learned affine',alpha=.8);ax.set_ylabel(label);ax.legend();ax.grid(alpha=.2)
            axs[-1].set_xlabel('Token index (0 = CLS)')
        elif view=='change':
            prev=array(stages[section]['block_input' if key=='residual1' else 'residual1'])[0];f=spatial(np.linalg.norm(patch_only(m-prev),axis=1),rgb,token,p,False,'L2 magnitude of added update')
        else:f=spatial(np.linalg.norm(patches,axis=1),rgb,token,p,False,f'{title} • L2 magnitude per patch')
    return encode(f)
