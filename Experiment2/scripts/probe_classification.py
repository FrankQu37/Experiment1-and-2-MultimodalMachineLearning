"""用相同的论文标题与摘要比较两种模型和三种分类方法。"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from probe_papers import ROOT, TOPICS, samples
from probe_vqa import monitor

GROUPS = TOPICS[:3] + [["目标检测", "图像分割", "图像分类"]]
LABELS = sum(GROUPS, [])
TASK = "Determine whether the primary research topic of the given academic paper belongs to the specified field."
RETRIEVAL = "Given a research area, retrieve academic papers whose primary contribution is in that area."
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
          'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def inputs():
    appendix = (ROOT / "Experiment2.md").read_text(encoding="utf-8")
    pairs = re.findall(r"^\| (.*?) \| \[PDF\]\(https://arxiv.org/pdf/([\d.]+)\)", appendix, re.M)
    abstracts = samples()
    assert len(pairs) == 50 and set(abstracts) == {k for _, k in pairs}
    return [(key, title, f"Title: {title}\nAbstract: {abstracts[key]}") for title, key in pairs]


def run(mode):
    data = inputs()
    start = time.perf_counter()
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    embed = mode in ("Embedding", "Retrieval")
    model_name = "Embedding" if embed else "Reranker"
    path = ROOT / "models" / f"Qwen3-{model_name}-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    cls = AutoModel if embed else AutoModelForCausalLM
    model = cls.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa").eval().cuda()
    torch.cuda.synchronize()
    t = time.perf_counter()
    print(mode, "init", round(t-start, 2), flush=True)
    binary_ids = tokenizer.convert_tokens_to_ids(["no", "yes"])

    @torch.inference_mode()
    def predict(strings):
        batch = tokenizer(strings, padding=True, return_tensors="pt").to("cuda")
        if embed:
            h = model(**batch, use_cache=False).last_hidden_state[:, -1].float()
            return torch.nn.functional.normalize(h, dim=-1).cpu()
        out = model(**batch, use_cache=False, logits_to_keep=1)
        return out.logits[:, -1, binary_ids].float().softmax(-1)[:, 1].cpu()

    if embed:
        instruction = RETRIEVAL if mode == "Retrieval" else TASK
        tv = torch.cat([predict([f"Instruct: {instruction}\nQuery:{label}"]) for label in LABELS])
    for n, (key, title, doc) in enumerate(data, 1):
        if embed:
            scores = (tv @ predict([doc])[0])
        else:
            pairs = [f"{PREFIX}<Instruct>: {TASK}\n<Query>: {label}\n<Document>: {doc}{SUFFIX}"
                     for label in LABELS]
            scores = torch.cat([predict(pairs[i:i+3]) for i in range(0, len(pairs), 3)])
        assert torch.isfinite(scores).all()
        print(json.dumps([mode, n, key, title, [round(x, 6) for x in scores.tolist()]]), flush=True)
    print(mode, "inference", round(time.perf_counter()-t, 2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for mode in ["Embedding", "Reranker", "Retrieval"]:
            subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), mode], check=True)
    else:
        with monitor():
            run(sys.argv[1])
