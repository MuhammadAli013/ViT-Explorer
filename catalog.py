from lessons import LESSONS
from teaching import D, view_guide
"""Architecture metadata: the UI is driven by these named stages, not a generic plot gallery."""
def op(key,name,shape,formula,description,kind='tokens'):
    inp,action,example,detail=LESSONS[key]
    return dict(key=key,name=name,shape=shape,input_shape=inp,action=action,example=example,detail=detail,formula=formula,description=description,kind=kind,teaching=D[key])
INITIAL=[
('Image preparation',[op('pixel_values','Model input','1 × 3 × 224 × 224','x = normalize(resize(RGB))','The exact image seen by the model. Select a patch to see its pixels.','pixels'),op('raw_patches','Split into patches','1 × 196 × 768','16 × 16 × 3 = 768','Each non-overlapping patch is flattened in channel-first order. Token 1 corresponds to the top-left patch.','patches')]),
('Learned patch projection',[op('projection_weights','Projection filters','768 × 3 × 16 × 16','W ∈ R^(768 × 768)','Each filter produces one feature per patch; these are learned weights, not image activations.','filters'),op('conv_grid','Convolution output','1 × 768 × 14 × 14','Conv2d(3,768,k=16,s=16)','All 768 feature maps on the 14 × 14 patch grid.','conv'),op('patch_tokens','Flatten + transpose','1 × 196 × 768','grid.flatten(2).transpose(1,2)','One learned 768-element vector per patch. The spatial order is preserved.'),op('linear_patch_tokens','Equivalent linear projection','1 × 196 × 768','P Wᵀ + b','Alternative calculation, not another sequential layer. Its output matches the convolution.')]),
('Token sequence',[op('cls_token','Learned CLS token','1 × 1 × 768','c ∈ R^768','A learned vector shared by all images before attention. No spatial position.','vector'),op('joined_tokens','Prepend CLS','1 × 197 × 768','[CLS; patch tokens]','Token 0 is CLS, 1–196 are spatial tokens.'),op('position_embeddings','Learned positions','1 × 197 × 768','Epos ∈ R^(197 × 768)','One learned position vector per token. Independent of the input image.','position'),op('positioned_tokens','Add position vectors','1 × 197 × 768','Z = tokens + Epos','Element-wise sum, not concatenation.'),op('embedding_output','Embedding dropout / output','1 × 197 × 768','Z₀ = dropout(Z)','Dropout is disabled during inference. This enters Block 1.')])]
BLOCK=[
('Input and normalization',[op('block_input','Block input X','1 × 197 × 768','X = previous block output','One CLS token and 196 patch tokens.'),op('norm1','LayerNorm 1','1 × 197 × 768','γ (X − μ) / √(σ² + ε) + β','Normalize each token over 768 features; learned scale and bias follow.','norm')]),
('Query, key and value — parallel branches',[op('q_linear','Query projection','1 × 197 × 768','Q = U Wqᵀ + bq','Query vectors encode matching requests.'),op('k_linear','Key projection','1 × 197 × 768','K = U Wkᵀ + bk','Key vectors are compared with queries.'),op('v_linear','Value projection','1 × 197 × 768','V = U Wvᵀ + bv','Value vectors carry information that attention aggregates.'),op('q','Query heads','1 × 12 × 197 × 64','reshape → transpose','All 197 tokens appear in every head.','heads'),op('k','Key heads','1 × 12 × 197 × 64','reshape → transpose','64 key features per head.','heads'),op('v','Value heads','1 × 12 × 197 × 64','reshape → transpose','64 value features per head.','heads')]),
('Attention and aggregation',[op('raw_scores','Query–key dot products','1 × 12 × 197 × 197','S = Q Kᵀ','Rows are queries, columns are keys. Signed compatibility scores.','attention'),op('scaled_scores','Scale scores','1 × 12 × 197 × 197','S / √64 = S / 8','Scaling stabilizes softmax.','attention'),op('attention_weights','Softmax attention','1 × 12 × 197 × 197','A = softmax(S_scaled, across keys)','Each query row sums to one across all keys including CLS.','attention'),op('attention_after_dropout','Attention dropout','1 × 12 × 197 × 197','dropout(A)','Identity during inference.','attention'),op('head_context','Weighted values','1 × 12 × 197 × 64','C = A V','Each query receives a weighted sum of value vectors.','heads'),op('concat_heads','Concatenate heads','1 × 197 × 768','12 × 64 = 768','Merge heads for each token, not across tokens.'),op('attention_projection','Output projection','1 × 197 × 768','O = C Woᵀ + bo','A learned projection mixes head features.'),op('attention_output','Output dropout','1 × 197 × 768','dropout(O)','Identity during inference.')]),
('Residual 1 and normalization',[op('residual1','Add original input','1 × 197 × 768','R = X + O','First skip connection bypasses normalization and attention.','residual'),op('norm2','LayerNorm 2','1 × 197 × 768','LN₂(R)','Normalizes the updated tokens, not the original input.','norm')]),
('Feed-forward network',[op('mlp_fc1','Expand features','1 × 197 × 3072','H = LN₂(R) W1ᵀ + b1','Each token is independently expanded to 3072 learned features.','mlp'),op('mlp_gelu','GELU activation','1 × 197 × 3072','GELU(H)','Nonlinear transformation of the expanded features.','mlp'),op('mlp_fc2','Compress features','1 × 197 × 768','F = GELU(H) W2ᵀ + b2','Returns each token to 768 features.'),op('mlp_output','MLP dropout','1 × 197 × 768','dropout(F)','Identity during inference.')]),
('Residual 2 / block output',[op('block_output','Add residual / output','1 × 197 × 768','Y = R + F','Second skip connection bypasses LayerNorm 2 and the MLP. Y enters the next block.','residual')])]
FINAL=[('Readout',[op('encoder_output','Encoder output','1 × 197 × 768','Z₁₂','Last transformer block output.'),op('final_norm','Final LayerNorm','1 × 197 × 768','LN(Z₁₂)','Final normalization before classification.','norm'),op('final_cls','Extract CLS','1 × 768','Z[:,0,:]','Only the final CLS token enters the classifier.','vector')]),('Classifier',[op('logits','Linear classification head','1 × 1000','logits = CLS Wcᵀ + bc','One unnormalized score per ImageNet class.','classes'),op('probabilities','Softmax probabilities','1 × 1000','p = softmax(logits)','Normalized distribution over the 1000 classes.','classes')])]

def groups(section): return INITIAL if section==0 else FINAL if section==13 else BLOCK

def find(section,key):
    for _,ops in groups(section):
        for o in ops:
            if o['key']==key:return o
    raise KeyError(key)

VIEWS={
'pixels':[('image','Model image + selected patch'),('rgb','RGB channels of patch')],
'patches':[('patch','Selected patch image'),('rgb','Selected patch normalized RGB values'),('matrix','All raw patch vectors')],
'filters':[('filter','Learned filter RGB weights'),('energy','Corresponding image response')],
'conv':[('energy','Token feature magnitude'),('channel','Selected learned feature map'),('matrix','Patch feature matrix'),('rank','Most active features in selected patch')],
'position':[('similarity','Position similarity to selected token'),('matrix','Position embedding matrix'),('rank','Largest components of selected position'),('channel','Position feature across patches')],
'vector':[('vector','Full vector'),('rank','Largest absolute components')],
'heads':[('energy','Head feature magnitude across patches'),('rank','Most active head features for selected token'),('channel','Selected head feature across patches'),('matrix','Token × head feature matrix'),('similarity','Cosine similarity to selected token')],
'attention':[('query','Selected query → all image patches'),('matrix','Full query × key matrix'),('rank','Top keys for selected query')],
'norm':[('energy','Token feature magnitude'),('norm','Per-token mean and standard deviation'),('rank','Most active features for selected token'),('channel','Selected feature across patches'),('matrix','Full token × feature matrix')],
'mlp':[('energy','Neuron activation magnitude per patch'),('activity','Fraction of positive neurons per patch'),('rank','Top neurons for selected token'),('channel','Selected neuron across patches'),('matrix','Token × neuron matrix')],
'residual':[('energy','Output token magnitude'),('change','Magnitude of residual update'),('rank','Top features in selected token'),('channel','Selected feature across patches'),('matrix','Token × feature matrix')],
'classes':[('top','Top 10 classes'),('vector','All 1000 class scores')],
'tokens':[('energy','Token feature magnitude'),('rank','Most active features for selected token'),('channel','Selected feature across patches'),('matrix','Full token × feature matrix'),('similarity','Cosine similarity to selected token')]
}

# Curated, task-specific defaults. Token selection depends on view, not just tensor kind.
VIEWS['norm']=[('norm','Before / after normalization'),('energy','Spatial feature magnitude'),('rank','Selected token components')]
VIEWS['residual']=[('change','Spatial magnitude of added update'),('energy','Output token magnitude'),('rank','Selected token components')]
VIEWS['mlp']=[('rank','Strongest neurons for selected token'),('activity','Fraction of positive neurons per patch'),('energy','Spatial activation magnitude'),('channel','Individual neuron response')]
VIEWS['position']=[('similarity','Position similarity to selected token'),('matrix','Position embedding matrix'),('rank','Selected position components')]
VIEWS['heads']=[('matrix','Token × head feature matrix'),('energy','Spatial head feature magnitude'),('rank','Selected token head features'),('channel','Individual head feature response')]
VIEWS['attention']=[('query','Query → spatial keys'),('matrix','Full query × key matrix'),('rank','Strongest keys for query')]
VIEWS['pixels']=[('image','Model image + selected patch'),('rgb','Selected patch RGB values')]
