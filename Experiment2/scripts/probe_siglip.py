"""在 COCO128 上离线对比中英文搜图结果，不写入索引。"""
import sys
import time
from probe_vqa import ROOT, monitor

CASES = [
    (25, "两只长颈鹿", "Two giraffes"),
    (30, "白色花瓶里插着鲜花", "Flowers in a white vase"),
    (9, "午餐盒中的西兰花", "Broccoli in a lunch box"),
    (42, "一只趴在鞋子上的小狗", "A dog lying on shoes"),
]

def main():
    start=time.perf_counter()
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    path=ROOT/"models"/"siglip2-base-patch16-224"
    proc=AutoProcessor.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16).eval().cuda()
    files=sorted((ROOT/"data/images").rglob("*.jpg"))
    ids=[int(f.stem) for f in files]
    def memory():
        return "peak allocated/reserved %.0f/%.0f MiB"%(torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
    torch.cuda.synchronize()
    print(torch.cuda.get_device_name(0),model.dtype,proc.tokenizer.__class__.__name__,"load %.2fs"%(time.perf_counter()-start),memory())
    def norm(x):
        return torch.nn.functional.normalize(x.float(),dim=-1).cpu()
    with torch.inference_mode():
        for batch in (1,8):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            parts=[]
            for i in range(0,len(files),batch):
                images=[]
                for file in files[i:i+batch]:
                    with Image.open(file) as im:
                        images.append(im.convert("RGB"))
                pixels=proc.image_processor(images=images,return_tensors="pt").pixel_values
                parts.append(norm(model.get_image_features(pixel_values=pixels.to("cuda",model.dtype))))
            vectors=torch.cat(parts)
            print("images",list(vectors.shape),batch,"per batch","%.2fs"%(time.perf_counter()-t),memory())
            assert torch.isfinite(vectors).all()
            for target,zh,en in CASES:
                for q in (zh,en):
                    t=time.perf_counter()
                    inputs=proc.tokenizer(q.lower(),padding="max_length",truncation=True,max_length=64,return_tensors="pt")
                    text=norm(model.get_text_features(input_ids=inputs.input_ids.cuda()))
                    scores=(text@vectors.T)[0]
                    assert torch.isfinite(scores).all()
                    order=scores.argsort(descending=True).tolist()
                    print(q, " ".join(f"{ids[i]}={scores[i]:.4f}" for i in order[:5]),
                          "target rank",order.index(ids.index(target))+1,"%.3fs"%(time.perf_counter()-t))
            print(memory())

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with monitor():
        main()
