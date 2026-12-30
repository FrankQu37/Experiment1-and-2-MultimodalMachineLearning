"""分两个 CUDA 进程对同一批文本依次执行向量检索和重排。"""
import json
import subprocess
import sys
import time
from pathlib import Path
import pymupdf
from probe_papers import QUERIES, samples
from probe_vqa import ROOT, monitor

TASK="Given a research question, retrieve relevant scientific papers that answer the question."
WHY="Transformer 为什么使用多头注意力机制？"
def passages():
    text={}
    with pymupdf.open(next((ROOT/"data/papers").rglob("*1706.03762*.pdf"))) as pdf:
        for page, start in [(3,"Encoder:"),(4,"We call our particular"),(4,"Instead of performing"),
                            (5,"Multi-head attention allows"),(5,"In this work we employ"),
                            (5,"Similarly, self-attention"),(6,"Since our model contains"),
                            (6,"We also experimented")]:
            block=next(b[4] for b in pdf[page-1].get_text("blocks") if start in b[4])
            text[f"p{page}-{start}"]=" ".join(block.split())
    return text

def retrieve(docs, blocks):
    import torch
    from transformers import AutoTokenizer,AutoModel
    path=ROOT/"models"/"Qwen3-Embedding-0.6B"
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    model=AutoModel.from_pretrained(path,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).eval().cuda()
    def encode(text):
        batch=tok(text,return_tensors="pt").to("cuda")
        output=model(**batch,use_cache=False).last_hidden_state[:,-1,:].float()
        return torch.nn.functional.normalize(output,dim=1).cpu()
    ranking={}
    with torch.inference_mode():
        for group,questions in [(docs,QUERIES),(blocks,[WHY])]:
            vectors=torch.cat([encode(t) for t in group.values()])
            for q in questions:
                scores=(encode(f"Instruct: {TASK}\nQuery:{q}")@vectors.T)[0]
                ranking[q]=[list(group)[i] for i in scores.argsort(descending=True)[:10]]
    print(json.dumps(ranking))

def rerank(ranking,all_docs):
    start=time.perf_counter()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    path=ROOT/"models"/"Qwen3-Reranker-0.6B"
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).eval().cuda()
    torch.cuda.synchronize()
    print(torch.cuda.get_device_name(0),model.dtype,"load %.2fs"%(time.perf_counter()-start))
    ids=tokenizer.convert_tokens_to_ids(["no","yes"])
    prefix='<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suffix="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    @torch.inference_mode()
    def score(q,key):
        prompt=f"{prefix}<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {all_docs[key]}{suffix}"
        x=tokenizer(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
        logits=model(**x,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float()
        return logits.softmax(dim=-1)[1].item()
    score(QUERIES[0],ranking[QUERIES[0]][0])
    for q,keys in ranking.items():
        t=time.perf_counter()
        scores={}
        for i,key in enumerate(keys):
            scores[key]=score(q,key)
            if i==4:
                five=time.perf_counter()-t
        print(q, "5/total %.3fs/%.3fs"%(five,time.perf_counter()-t))
        print("before",keys)
        print("after", " ".join(f"{k}={scores[k]:.5f}" for k in sorted(scores,key=scores.get,reverse=True)))
    print("Torch peak MiB: allocated %.0f reserved %.0f"%(torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--retrieve" in sys.argv:
        retrieve(samples(),passages())
    else:
        result=subprocess.check_output([sys.executable,"-B",str(Path(__file__).resolve()),"--retrieve"])
        docs=samples()|passages()
        with monitor():
            rerank(json.loads(result),docs)
