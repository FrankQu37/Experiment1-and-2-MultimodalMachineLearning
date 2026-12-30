"""图文检索、英文描述与单轮图片问答。"""
from pathlib import Path

import config as cfg
from .database import VectorDatabase
from .utils import changes, progress, require_file, scan_files


def _encode(paths):
    from .models import SigLIPModel
    encoder = SigLIPModel()
    vectors = {}
    for start in range(0, len(paths), cfg.IMAGE_BATCH_SIZE):
        batch = paths[start:start + cfg.IMAGE_BATCH_SIZE]
        try:
            vectors.update(zip(batch, encoder.encode_images(batch)))
        except (OSError, ValueError):
            # 遇到无法解码的图片时逐张重试，保留同一批内的有效图片。
            for path in batch:
                try:
                    vectors[path] = encoder.encode_images([path])[0]
                except (OSError, ValueError) as error:
                    progress(f"图片读取失败，已跳过 {path}：{error}")
    return vectors


def index_images(directory):
    root, files = scan_files(directory, cfg.IMAGE_EXTENSIONS)
    added = 0
    with VectorDatabase() as db:
        indexed = db.paths("images")
        new, missing = changes(root, files, indexed)
        for path in missing:
            db.delete("images", indexed[path])
        vectors = _encode(new) if new else {}
        if vectors:
            from .models import SmolVLMModel
            model = SmolVLMModel()
            for i, (path, vector) in enumerate(vectors.items(), 1):
                progress(f"[{i}/{len(vectors)}] 正在生成描述：{path.name}")
                try:
                    caption = model.caption(path)
                    db.add_image(path, caption, vector)
                    added += 1
                except Exception as error:
                    progress(f"图片导入失败 {path}：{error}")
    failed = len(new) - added
    print(f"图片同步完成，新增 {added}，移除 {len(missing)}，"
          f"跳过 {len(files)-len(new)}，失败 {failed}。")
    return int(bool(failed))


def search_image(query, top_k=cfg.DEFAULT_TOP_K):
    with VectorDatabase() as db:
        if not db.count("images"):
            progress("图片库为空，请先运行 index_images。")
            return
        from .models import SigLIPModel
        vector = SigLIPModel().encode_text(query)
        for rank, hit in enumerate(db.search("images", vector, top_k), 1):
            print(f"\n[{rank}] 相似度：{hit['score']:.4f}\n文件路径：{hit['path']}"
                  f"\n图片描述：{hit['caption']}")


def caption_image(path):
    path = Path(path).expanduser()
    if path.is_dir():
        _, found = scan_files(path, cfg.IMAGE_EXTENSIONS)
        files = sorted(found)
    else:
        files = [require_file(path, cfg.IMAGE_EXTENSIONS)]
    if not files:
        progress("目录中没有支持的图片。")
        return
    model = None
    failed = 0
    with VectorDatabase() as db:
        for i, file in enumerate(files, 1):
            caption = db.caption(file)
            if not caption:
                if model is None:
                    from .models import SmolVLMModel
                    model = SmolVLMModel()
                try:
                    caption = model.caption(file)
                except Exception as error:
                    progress(f"描述生成失败 {file}：{error}")
                    failed += 1
                    continue
            print(f"[{i}/{len(files)}] {file}\n图片描述：{caption}")
    return int(bool(failed))


def ask_image(path, question):
    file = require_file(path, cfg.IMAGE_EXTENSIONS)
    from .models import SmolVLMModel
    answer = SmolVLMModel().ask(file, question)
    print(f"图片：{file}\n问题：{question}\n回答：{answer}")
