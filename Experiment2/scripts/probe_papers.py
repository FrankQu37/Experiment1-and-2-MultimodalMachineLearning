"""离线验证作业论文的摘要检索和主题匹配，不建库或移动文件。"""
import re
import sys
import time
import unicodedata
import pymupdf
from probe_vqa import ROOT, monitor

QUERIES = [
    "如何解决深层神经网络中的退化问题？",
    "How can we address the degradation problem in very deep neural networks?",
    "如何在不使用循环和卷积的情况下仅依靠注意力完成机器翻译？",
    "如何利用自然语言监督训练可迁移的视觉模型？",
    "如何在生成回答时从外部文档中检索知识？",
    "怎样通过逐步去噪来生成高质量图像？",
    "如何限制新旧策略的差异以稳定强化学习训练？",
    "如何用开源视觉语言动作模型控制不同的机器人？",
]
TOPICS = [
    ["Computer Vision","Natural Language Processing","Multimodal Learning",
     "Generative Models","Reinforcement Learning","Embodied AI"],
    ["计算机视觉","自然语言处理","多模态学习","生成模型","强化学习","具身智能"],
    ["CV","NLP","RL"],
    ["Computer Vision","Natural Language Processing","Reinforcement Learning"],
    ["计算机视觉","自然语言处理","强化学习"],
]
EXAMPLES = ["1512.03385","1810.04805","2103.00020","2006.11239","1707.06347",
            "2406.09246","2501.12948","1803.10122","1706.03762","1506.02640"]
# 对缺少 Abstract 标题的七篇论文，用开篇文字定位摘要。
OPENING = r"Large-scale visual generators|We study how vision-language|We present Segment Anything Model|We introduce SigLIP 2|Modern artificial intelligence|A major challenge for modern AI|We present V-JEPA2.1"

def samples():
    docs = {}
    for p in sorted((ROOT / "data/papers").rglob("*.pdf")):
        key = p.stem.split("[")[-1].rstrip("]")
        with pymupdf.open(p) as pdf:
            text = pdf[0].get_text()
            match = re.search(r"(?i)\babstract\b[.:\s—]*",text)
            start = match.end() if match else re.search(OPENING, text).start()
            body = text[start:]
            body = re.split(r"(?m)^(?:Qwen3\.5 Vision-Language Model|Date:)",body)[0]
            if key == "2406.09246":
                body = body.split("∗:")[0] + "\n" + pdf[1].get_text()
            if key == "2410.24164":
                body = re.sub(r"Physical Intelligence, San Francisco.*?built on top", "built on top", body, flags=re.S)
            body = re.split(r"(?im)^(?:(?:1\.?\s*)?introduction\b|arxiv:|∗equal|correspond|project page:|code:|figure 1|SimpleQA|0\.72|keywords:)",body)[0]
            body = unicodedata.normalize("NFKC", re.sub(r"(?<=\w)-\n(?=[a-z])","",body))
            docs[key] = " ".join(body.split()).strip(" 1\n")
    return docs

def run(mode):
    docs = samples()
    if mode=="check":
        for k,v in docs.items():
            print(k,len(v),v[:33],"...",v[-47:])
        return
    start=time.perf_counter()
    import torch
    from transformers import AutoTokenizer,AutoModel
    path=ROOT/"models"/"Qwen3-Embedding-0.6B"
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    model=AutoModel.from_pretrained(path,dtype=torch.bfloat16,attn_implementation="sdpa",
                                   local_files_only=True).eval().cuda()
    def memory():
        return "allocated/reserved peak MiB: %.0f/%.0f"%(torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
    torch.cuda.synchronize()
    print(torch.cuda.get_device_name(0),model.dtype,"load %.2fs"%(time.perf_counter()-start),memory())
    @torch.inference_mode()
    def forward(batch):
        h=model(**batch,use_cache=False).last_hidden_state[:,-1,:].float()
        return torch.nn.functional.normalize(h,dim=1).cpu()
    def embed(texts):
        return torch.cat([forward(tok(t,return_tensors="pt").to("cuda")) for t in texts])
    ids=list(docs)
    lengths=tok(list(docs.values()),return_length=True)["length"]
    print("documents",len(ids),"token range",min(lengths),max(lengths))
    t=time.perf_counter()
    vectors=embed(docs.values())
    assert torch.isfinite(vectors).all()
    print("abstract vectors",list(vectors.shape),"%.2fs"%(time.perf_counter()-t),memory())
    queries=embed(["Instruct: Given a research question, retrieve relevant scientific papers that answer the question.\nQuery:"+q for q in QUERIES])
    for q,s in zip(QUERIES,queries@vectors.T):
        print(q, " ".join(f"{ids[i]}={s[i]:.4f}" for i in s.argsort(descending=True)[:5]))
    for topics in TOPICS:
        tv=embed(["Instruct: Given a research area, retrieve academic papers whose primary contribution is in that area.\nQuery:"+s for s in topics])
        print(topics)
        for k in EXAMPLES:
            s=tv@vectors[ids.index(k)]
            print(k," ".join(f"{topics[i]}={s[i]:.3f}" for i in s.argsort(descending=True)[:2]))
    tokens=tok("\n".join(docs.values()),return_tensors="pt")["input_ids"]
    for n in [128,512,1024,2048,4096]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x=tokens[:,:n].cuda()
        batch=dict(input_ids=x,attention_mask=torch.ones_like(x))
        assert x.shape[1]==n
        try:
            times=[]
            for i in range(4):
                t=time.perf_counter()
                v=forward(batch)
                times.append(time.perf_counter()-t)
                assert torch.isfinite(v).all()
            print(n,"tokens median %.3fs"%sorted(times[1:])[1],memory())
        except torch.cuda.OutOfMemoryError:
            print(n,"OOM")
            break
if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "check" in sys.argv:
        run("check")
    else:
        with monitor():
            run("embed")
