# -*- coding: utf-8 -*-
import os
os.environ.setdefault("HF_ENDPOINT","https://hf-mirror.com")
import torch
from torch.nn import functional as F
from transformers import ProphetNetTokenizer, ProphetNetForConditionalGeneration, DataCollatorForSeq2Seq
tok = ProphetNetTokenizer.from_pretrained("microsoft/prophetnet-large-uncased-cnndm")
model = ProphetNetForConditionalGeneration.from_pretrained("microsoft/prophetnet-large-uncased-cnndm").cuda().train()
print("model loaded")
inp = ["A: hi. B: hello, how are you? A: I am fine, just working on a report for the meeting. B: sounds good, let me know if you need help.",
       "A: did you send the email? B: yes, I sent it this morning to the whole team. A: great, thanks."]
tgt = ["A and B discuss a report for a meeting; B offers help.",
       "B confirms sending the morning email to the team; A thanks."]
enc = tok(inp, max_length=512, truncation=True, padding=True, return_tensors="pt").to("cuda")
with tok.as_target_tokenizer():
    lab = tok(tgt, max_length=128, truncation=True, padding=True, return_tensors="pt")
labels = lab["input_ids"].to("cuda")
labels[labels == tok.pad_token_id] = -100
inputs = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}
o1 = model(**inputs); o2 = model(**inputs)
print("logits", tuple(o1.logits.shape), "labels", tuple(labels.shape))
ce = 0.5*(o1.loss + o2.loss)
lp1 = F.log_softmax(o1.logits,-1); lp2 = F.log_softmax(o2.logits,-1)
kl = 0.5*(F.kl_div(lp1, lp2.exp(), reduction="none").sum(-1) + F.kl_div(lp2, lp1.exp(), reduction="none").sum(-1))
mask = (labels != -100).float()
klv = (kl*mask).sum()/mask.sum().clamp(min=1.0)
print("ce", float(ce), "kl", float(klv), "total(a=1)", float(ce+1.0*klv))
print("SMOKE_OK")