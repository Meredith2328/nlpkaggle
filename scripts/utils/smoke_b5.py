import os
os.environ.setdefault("HF_ENDPOINT","https://hf-mirror.com")
import torch, numpy as np
from torch.nn import functional as F
import pandas as pd
from transformers import BartTokenizer, BartForConditionalGeneration
tok = BartTokenizer.from_pretrained("facebook/bart-large-xsum")
model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-xsum").cuda().eval()
print("loaded bart-large-xsum", f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M")
df = pd.read_csv("/home/ubuntu/nlpkaggle/data/train.csv")
texts = df.dialogue.tolist()[:32]
enc = model.model.encoder
n = len(enc.layers)
acts={}; 
def mk(li):
    def h(m,i,o): acts[li]=o[0] if isinstance(o,tuple) else o
    return h
hh=[enc.layers[k].register_forward_hook(mk(k)) for k in range(n)]
sims=np.zeros(n); cnt=0
for i in range(0,len(texts),8):
    eo=tok(texts[i:i+8],max_length=512,truncation=True,padding=True,return_tensors="pt").to("cuda")
    with torch.no_grad(): enc(input_ids=eo.input_ids,attention_mask=eo.attention_mask)
    for li in range(1,n):
        a=acts[li].float().reshape(-1,acts[li].size(-1)); b=acts[li-1].float().reshape(-1,acts[li-1].size(-1))
        sims[li]+=float(F.cosine_similarity(a,b,dim=-1).mean().item())
    cnt+=1
for h in hh: h.remove()
sims=sims/max(cnt,1)
print("sims:",[round(float(x),4) for x in sims])
order=sorted(range(1,n),key=lambda i:-sims[i])
print("drop:",order[:1])
# R-Drop one batch
inp=["A: hi. B: hello. A: working on report. B: need help?","A: sent email? B: yes this morning."]
tgt=["A and B discuss a report; B offers help.","B confirms sending the morning email."]
e=tok(inp,max_length=512,truncation=True,padding=True,return_tensors="pt").to("cuda")
with tok.as_target_tokenizer(): l=tok(tgt,max_length=128,truncation=True,padding=True,return_tensors="pt")["input_ids"].to("cuda")
l[l==tok.pad_token_id]=-100
inputs={"input_ids":e.input_ids,"attention_mask":e.attention_mask,"labels":l}
model.train()
o1=model(**inputs); o2=model(**inputs)
lp1=F.log_softmax(o1.logits,-1);lp2=F.log_softmax(o2.logits,-1)
kl=0.5*(F.kl_div(lp1,lp2.exp(),reduction="none").sum(-1)+F.kl_div(lp2,lp1.exp(),reduction="none").sum(-1))
mask=(l!=-100).float()
klv=(kl*mask).sum()/mask.sum().clamp(min=1)
print("rdrop ce",float(0.5*(o1.loss+o2.loss)),"kl",float(klv))
print("SMOKE_OK")