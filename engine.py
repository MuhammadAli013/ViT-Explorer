"""Single-image, inference-only ViT trace, for both HF module layouts."""
import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

MODEL_ID = 'google/vit-base-patch16-224'

def blocks(model):
    v=model.vit
    return v.layers if hasattr(v,'layers') else v.encoder.layer

def modules(block):
    a=block.attention
    if hasattr(a,'q_proj'):
        m=block.mlp
        return a.q_proj,a.k_proj,a.v_proj,a.o_proj,m.fc1,m.activation_fn,m.fc2
    t=a.attention; m=block.intermediate
    return t.query,t.key,t.value,a.output.dense,m.dense,m.intermediate_act_fn,block.output.dense

@torch.inference_mode()
def trace_block(block,x,heads):
    b,n,d=x.shape; h=d//heads
    ql,kl,vl,proj,fc1,act,fc2=modules(block)
    s={'block_input':x,'norm1':block.layernorm_before(x)}
    for key,mod in zip(('q','k','v'),(ql,kl,vl)):
        z=mod(s['norm1']); s[key+'_linear']=z; s[key]=z.reshape(b,n,heads,h).transpose(1,2)
    s['raw_scores']=s['q']@s['k'].transpose(-1,-2)
    s['scaled_scores']=s['raw_scores']*(h**-0.5)
    s['attention_weights']=s['scaled_scores'].softmax(-1,dtype=torch.float32).to(x.dtype)
    # Dropout is identity at evaluation time, irrespective of configured probability.
    s['attention_after_dropout']=s['attention_weights']
    s['head_context']=s['attention_after_dropout']@s['v']
    s['concat_heads']=s['head_context'].transpose(1,2).reshape(b,n,d)
    s['attention_projection']=proj(s['concat_heads']); s['attention_output']=s['attention_projection']
    s['residual1']=x+s['attention_output']; s['norm2']=block.layernorm_after(s['residual1'])
    s['mlp_fc1']=fc1(s['norm2']); s['mlp_gelu']=act(s['mlp_fc1']); s['mlp_fc2']=fc2(s['mlp_gelu'])
    s['mlp_output']=s['mlp_fc2']; s['block_output']=s['residual1']+s['mlp_output']
    return s

@torch.inference_mode()
def trace_model(model,x):
    assert not model.training
    e=model.vit.embeddings; conv=e.patch_embeddings.projection
    p=conv.kernel_size[0]; grid=conv(x); patches=F.unfold(x,kernel_size=p,stride=p).transpose(1,2)
    tokens=grid.flatten(2).transpose(1,2); cls=e.cls_token.expand(x.shape[0],-1,-1)
    joined=torch.cat([cls,tokens],1); pos=e.position_embeddings; positioned=joined+pos
    initial=dict(pixel_values=x,raw_patches=patches,projection_weights=conv.weight,conv_grid=grid,patch_tokens=tokens,
                 linear_patch_tokens=F.linear(patches,conv.weight.flatten(1),conv.bias),cls_token=cls,joined_tokens=joined,
                 position_embeddings=pos,positioned_tokens=positioned,embedding_output=positioned)
    def cpu(d):
        cache={}; out={}
        for k,v in d.items():
            if id(v) not in cache: cache[id(v)]=v.detach().cpu()
            out[k]=cache[id(v)]
        return out
    stages=[cpu(initial)]; y=positioned
    for block in blocks(model):
        s=trace_block(block,y,model.config.num_attention_heads); y=s['block_output']; stages.append(cpu(s))
    norm=model.vit.layernorm(y); final_cls=norm[:,0]; logits=model.classifier(final_cls)
    stages.append(cpu(dict(encoder_output=y,final_norm=norm,final_cls=final_cls,logits=logits,probabilities=logits.softmax(-1))))
    return stages

@torch.inference_mode()
def validate(model,x,stages):
    native={}; handles=[]
    def capture(i):
        def hook(m,args,out):
            native[i]=(out[0] if isinstance(out,(tuple,list)) else out).detach().cpu()
        return hook
    try:
        handles.append(model.vit.embeddings.register_forward_hook(capture(0)))
        for i,b in enumerate(blocks(model),1): handles.append(b.register_forward_hook(capture(i)))
        ref=model(pixel_values=x,return_dict=True).logits.detach().cpu()
    finally:
        for h in handles: h.remove()
    checks=[]
    def check(name,a,b):
        checks.append(dict(name=name, max_error=float((a-b).abs().max()), passed=bool(torch.allclose(a,b,atol=5e-4,rtol=3e-4))))
    check('Patch projection: convolution vs linear',stages[0]['patch_tokens'],stages[0]['linear_patch_tokens'])
    check('Embedding output',stages[0]['embedding_output'],native[0])
    for i in range(1,len(stages)-1):
        check(f'Block {i}',stages[i]['block_output'],native[i])
        a=stages[i]['attention_weights'].sum(-1); check(f'Block {i} attention row sums',a,torch.ones_like(a))
    check('Classifier logits',stages[-1]['logits'],ref)
    return checks

class Engine:
    def __init__(self):
        from transformers import AutoImageProcessor, ViTForImageClassification
        import transformers
        self.version=transformers.__version__
        self.device=torch.device(os.environ.get('VIT_DEVICE','cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type=='cuda':
            torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        local=os.environ.get('VIT_OFFLINE','0')=='1'; model_id=os.environ.get('VIT_MODEL',MODEL_ID)
        self.processor=AutoImageProcessor.from_pretrained(model_id,use_fast=False,local_files_only=local)
        self.model=ViTForImageClassification.from_pretrained(model_id,attn_implementation='eager',local_files_only=local).to(self.device).eval()
        c=self.model.config
        if (c.image_size,c.patch_size,c.hidden_size,c.num_hidden_layers,c.num_attention_heads,c.intermediate_size,c.num_labels)!=(224,16,768,12,12,3072,1000):
            raise ValueError('V2 requires the specified ViT-B/16 ImageNet-1K architecture.')
        self.labels=[str(c.id2label.get(i,i)) for i in range(c.num_labels)]
    def run(self,image):
        x=self.processor(images=image,return_tensors='pt')['pixel_values'].to(self.device,dtype=torch.float32)
        a=x[0].detach().cpu(); p=self.processor
        if p.do_normalize: a=a*torch.tensor(p.image_std).view(3,1,1)+torch.tensor(p.image_mean).view(3,1,1)
        if p.do_rescale: a=a/float(p.rescale_factor)/255
        else: a=a/255
        rgb=(a.permute(1,2,0).clamp(0,1).numpy()*255).round().astype('uint8')
        stages=trace_model(self.model,x); checks=validate(self.model,x,stages)
        if not all(c['passed'] for c in checks):
            failures=[c['name'] for c in checks if not c['passed']]
            raise RuntimeError('Manual trace differs from native model: '+', '.join(failures))
        return stages,rgb,checks
