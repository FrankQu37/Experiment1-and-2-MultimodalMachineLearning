"""用 COCO128 单张图片离线验证 SmolVLM 的描述与问答。"""
import argparse
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "SmolVLM-500M-Instruct"
CASES = [
    (25, "What kind of animal is in this picture?"),
    (25, "How many giraffes are visible in this picture?"),
    (30, "What color is the vase?"),
    (9, "What green vegetable is in the yellow container?"),
    (42, "What is the dog lying on?"),
    (30, "Describe the image in one sentence."),
]


@contextmanager
def monitor():
    """采样整卡显存用量，包含 PyTorch 分配器之外的显存。"""
    samples = []
    with subprocess.Popen(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.free",
         "--format=csv,noheader,nounits", "-lms", "100"],
        stdout=subprocess.PIPE, text=True,
    ) as proc:
        def read():
            for line in proc.stdout:
                try:
                    used, free = map(int, line.split(","))
                except ValueError:
                    continue
                samples.append((used, free))

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            yield samples
        finally:
            proc.terminate()
            reader.join(timeout=3)
            if samples:
                print(f"GPU MiB: initial used={samples[0][0]}, peak sampled used="
                      f"{max(x for x, _ in samples)}, min sampled free="
                      f"{min(y for _, y in samples)}, samples={len(samples)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", type=int, choices=[512, 1024, 2048], default=1024)
    args = parser.parse_args()
    start = time.perf_counter()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this probe.")
    print(torch.cuda.get_device_name(0), torch.__version__, f"edge={args.edge}")
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    processor.image_processor.size = {"longest_edge": args.edge}
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using {dtype}, batch=1, max_new_tokens=48")
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).eval().to("cuda:0")
    assert all(p.is_cuda for p in model.parameters())
    torch.cuda.synchronize()
    print(f"Ready in {time.perf_counter()-start:.2f}s, "
          f"loaded allocation={torch.cuda.memory_allocated()/2**20:.0f} MiB")
    with torch.inference_mode():
        for number, question in CASES:
            t = time.perf_counter()
            with Image.open(ROOT / "data" / "images" / f"{number:012d}.jpg") as src:
                image = src.convert("RGB")
            chat = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": question}
            ]}]
            prompt = processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=prompt, images=[image], return_tensors="pt").to("cuda:0", dtype)
            out = model.generate(**inputs, do_sample=False, max_new_tokens=48)
            answer = processor.batch_decode(
                out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )[0].strip()
            torch.cuda.synchronize()
            print(f"{number:012d} | {question} | {answer} | "
                  f"{time.perf_counter()-t:.2f}s | tiles={inputs['pixel_values'].shape[1]}")
            del inputs, out
    print(f"Torch MiB: peak allocated={torch.cuda.max_memory_allocated()/2**20:.0f}, "
          f"peak reserved={torch.cuda.max_memory_reserved()/2**20:.0f}")


if __name__ == "__main__":
    with monitor():
        main()
