"""四个模型的本地推理接口。业务模块在需要推理时才导入本模块。"""
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText
from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer

import config as cfg
from .utils import progress

SEARCH_TASK = "Given a research question, retrieve relevant scientific papers that answer the question."
TOPIC_TASK = "Given a research area, retrieve academic papers whose primary contribution is in that area."


def _load(name, model_class):
    directory = cfg.MODEL_DIR / name
    if not (directory / "model.safetensors").is_file():
        raise FileNotFoundError(f"缺少 {name}，请先运行 python scripts/download_models.py")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    progress(f"正在加载 {name}（{device.upper()}，{dtype}）…")
    return model_class.from_pretrained(
        directory, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).eval().to(device)


def _tokenizer(name):
    return AutoTokenizer.from_pretrained(
        cfg.MODEL_DIR / name, local_files_only=True, padding_side="left"
    )


def _normalize(vectors):
    return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()


class EmbeddingModel:
    """查询带任务指令，论文原文直接编码。"""

    def __init__(self):
        self.model = _load(cfg.EMBEDDING, AutoModel)
        self.tokenizer = _tokenizer(cfg.EMBEDDING)

    @torch.inference_mode()
    def encode_documents(self, texts, limit=cfg.CHUNK_SIZE, batch_size=cfg.EMBEDDING_BATCH_SIZE):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=limit, return_tensors="pt"
            ).to(self.model.device)
            # 左填充保证每条序列的末尾都是有效 token。
            hidden = self.model(**batch, use_cache=False).last_hidden_state
            vectors.extend(_normalize(hidden[:, -1]))
        return vectors

    def encode_query(self, query):
        text = f"Instruct: {SEARCH_TASK}\nQuery:{query}"
        return self.encode_documents([text], cfg.QUERY_LIMIT)[0]

    def encode_topics(self, topics):
        texts = [f"Instruct: {TOPIC_TASK}\nQuery:{topic}" for topic in topics]
        return self.encode_documents(texts, cfg.QUERY_LIMIT)


class RerankerModel:
    """按模型给出的 yes/no 相对权重逐条打分，保持输入顺序。"""

    def __init__(self):
        self.model = _load(cfg.RERANKER, AutoModelForCausalLM)
        self.tokenizer = _tokenizer(cfg.RERANKER)
        self.answer_ids = self.tokenizer.convert_tokens_to_ids(["no", "yes"])

    @torch.inference_mode()
    def rerank(self, query, passages):
        # 文本超长时保留完整的对话格式和回答起始标记。
        prefix = (
            '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
            'and the Instruct provided. Note that the answer can only be "yes" or "no".'
            f"<|im_end|>\n<|im_start|>user\n<Instruct>: {SEARCH_TASK}\n<Query>: "
        )
        encode = self.tokenizer.encode
        start = encode(prefix) + encode(query)[:cfg.QUERY_LIMIT] + encode("\n<Document>: ")
        end = encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        room = cfg.RERANK_LIMIT - len(start) - len(end)
        scores = []
        for passage in passages:
            ids = start + encode(passage)[:room] + end
            x = torch.tensor([ids], device=self.model.device)
            output = self.model(input_ids=x, attention_mask=torch.ones_like(x),
                                use_cache=False, logits_to_keep=1)
            logits = output.logits[0, -1, self.answer_ids].float()
            scores.append(logits.softmax(-1)[1].item())
        return scores


def _rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class SigLIPModel:
    """将图像及中英文查询投影到同一向量空间。"""

    def __init__(self):
        self.model = _load(cfg.SIGLIP, AutoModel)
        self.image_processor = AutoImageProcessor.from_pretrained(
            cfg.MODEL_DIR / cfg.SIGLIP, local_files_only=True, use_fast=False
        )
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_DIR / cfg.SIGLIP, local_files_only=True)

    @torch.inference_mode()
    def encode_images(self, paths):
        """调用方按批传入路径，避免将整个图片库读入内存。"""
        images = [_rgb(p) for p in paths]
        pixels = self.image_processor(images=images, return_tensors="pt").pixel_values
        pixels = pixels.to(self.model.device, self.model.dtype)
        return _normalize(self.model.get_image_features(pixel_values=pixels))

    @torch.inference_mode()
    def encode_text(self, query):
        tokens = self.tokenizer(
            query.lower(), padding="max_length", truncation=True, max_length=64, return_tensors="pt"
        )
        ids = tokens.input_ids.to(self.model.device)
        return _normalize(self.model.get_text_features(input_ids=ids))[0]


class SmolVLMModel:
    """共用一个视觉语言模型，描述和问答分别采用不同的输入尺寸。"""

    def __init__(self):
        self.model = _load(cfg.SMOLVLM, AutoModelForImageTextToText)
        self.processor = AutoProcessor.from_pretrained(
            cfg.MODEL_DIR / cfg.SMOLVLM, local_files_only=True, use_fast=False
        )

    @torch.inference_mode()
    def _generate(self, path, question, edge, limit):
        self.processor.image_processor.size = {"longest_edge": edge}
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        batch = self.processor(text=prompt, images=[_rgb(path)], return_tensors="pt")
        batch = batch.to(self.model.device, self.model.dtype)
        output = self.model.generate(**batch, do_sample=False, max_new_tokens=limit)
        answer = output[:, batch.input_ids.shape[1]:]
        return self.processor.batch_decode(answer, skip_special_tokens=True)[0].strip()

    def caption(self, path):
        return self._generate(path, "Describe this image in one short sentence.",
                              cfg.CAPTION_IMAGE_SIZE, cfg.CAPTION_MAX_TOKENS)

    def ask(self, path, question):
        return self._generate(path, question, cfg.VQA_IMAGE_SIZE, cfg.VQA_MAX_TOKENS)
