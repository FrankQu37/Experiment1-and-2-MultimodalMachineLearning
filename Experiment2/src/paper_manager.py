"""论文索引、两阶段语义检索及单主题归档。"""
import numpy as np

import config as cfg
from .database import VectorDatabase
from .pdf_parser import classification_text, read_paper
from .utils import archive, changes, parse_topics, progress, require_file, scan_files


def _index(db, model, path):
    title, chunks = read_paper(path, model.tokenizer)
    vectors = model.encode_documents([c["text"] for c in chunks])
    return db.add_paper(path, title, chunks, vectors)


def index_papers(directory):
    root, files = scan_files(directory, cfg.PDF_EXTENSIONS)
    with VectorDatabase() as db:
        indexed = db.paths("papers")
        new, missing = changes(root, files, indexed)
        for path in missing:
            db.delete("papers", indexed[path])
        if new:
            from .models import EmbeddingModel
            model = EmbeddingModel()
        failed = 0
        for i, path in enumerate(new, 1):
            progress(f"[{i}/{len(new)}] 正在索引 {path.name}")
            try:
                _index(db, model, path)
            except Exception as error:
                failed += 1
                progress(f"索引失败，已跳过 {path}：{error}")
    print(f"论文同步完成，新增 {len(new)-failed}，移除 {len(missing)}，"
          f"跳过 {len(files)-len(new)}，失败 {failed}。")
    return int(bool(failed))


def _candidates(db, query_vector, total, limit):
    # 同一篇论文可能连续命中很多文本块，候选不足时再扩大检索范围。
    size = min(total, max(cfg.CANDIDATE_K, limit))
    while True:
        best = {}
        for hit in db.search("papers", query_vector, size):
            best.setdefault(hit["paper_id"], hit)
        if len(best) >= limit or size == total:
            return list(best.values())[:limit]
        size = min(total, size * 2)


def search_paper(query, top_k=cfg.DEFAULT_TOP_K, files_only=False):
    with VectorDatabase() as db:
        total = db.count("papers")
        if not total:
            progress("论文库为空，请先运行 index_papers。")
            return
        from .models import EmbeddingModel, RerankerModel
        model = EmbeddingModel()
        vector = model.encode_query(query)
        hits = _candidates(db, vector, total, max(top_k, cfg.RERANK_K))
    progress(f"正在重排 {len(hits)} 篇候选论文…")
    scores = RerankerModel().rerank(query, [h["text"] for h in hits])
    ranked = sorted(zip(scores, hits), key=lambda item: item[0], reverse=True)
    for rank, (score, hit) in enumerate(ranked[:top_k], 1):
        if files_only:
            print(hit["path"])
            continue
        text = hit["text"]
        if len(text) > cfg.SNIPPET_LENGTH:
            text = text[:cfg.SNIPPET_LENGTH-1] + "…"
        print(f"\n[{rank}] {hit['title']}\n重排分数：{score:.4f}  第 {hit['page']} 页"
              f"\n文件路径：{hit['path']}\n相关原文：{text}")


def _organize(root, files, topics, add_new):
    if not files:
        progress("目录中没有 PDF 文件。")
        return
    from .models import EmbeddingModel
    model = EmbeddingModel()
    topic_vectors = np.asarray(model.encode_topics(topics))
    failed = pending = 0
    with VectorDatabase() as db:
        indexed = db.paths("papers")
        for i, source in enumerate(files, 1):
            current = source
            try:
                doc = classification_text(source)
                vector = model.encode_documents([doc], cfg.CLASSIFICATION_LIMIT, batch_size=1)[0]
                scores = topic_vectors @ vector
                best = int(scores.argmax())
                low_score = scores[best] < cfg.CLASSIFICATION_THRESHOLD
                topic = cfg.UNCATEGORIZED_DIR if low_score else topics[best]
                current = archive(source, root, topic)
                # 若旧文件已被用户移除，目标路径可能还保留着过期索引。
                if current != source and current in indexed:
                    db.delete("papers", indexed.pop(current))
                if source in indexed:
                    paper_id = indexed.pop(source)
                    db.update_paper_path(paper_id, current)
                    indexed[current] = paper_id
                elif add_new:
                    indexed[current] = _index(db, model, current)
                pending += int(low_score)
                print(f"[{i}/{len(files)}] {source.name} → {current}（{scores[best]:.3f}）")
            except Exception as error:
                failed += 1
                progress(f"处理失败，文件位置 {current}：{error}")
    print(f"共 {len(files)} 篇，已分类 {len(files)-pending-failed}，待分类 {pending}，失败 {failed}。")
    return int(bool(failed))


def add_paper(path, topics):
    source = require_file(path, cfg.PDF_EXTENSIONS)
    return _organize(cfg.PAPER_LIBRARY_DIR, [source], parse_topics(topics), add_new=True)


def organize_papers(directory, topics):
    root, files = scan_files(directory, cfg.PDF_EXTENSIONS)
    return _organize(root, sorted(files), parse_topics(topics), add_new=False)
