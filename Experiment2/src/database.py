"""本地 Qdrant 索引。论文每块一条记录，图片每张一条记录。"""
from pathlib import Path
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient, models

import config as cfg


def _equals(field, value):
    return models.Filter(must=[models.FieldCondition(
        key=field, match=models.MatchValue(value=str(value))
    )])


class VectorDatabase:
    """用上下文管理器关闭本地数据库，及时释放目录锁。"""

    def __init__(self, directory=None):
        self.client = QdrantClient(path=str(directory or cfg.DB_DIR))
        try:
            for name, size in cfg.COLLECTIONS.items():
                if not self.client.collection_exists(name):
                    params = models.VectorParams(size=size, distance=models.Distance.COSINE)
                    self.client.create_collection(name, vectors_config=params)
        except Exception:
            self.client.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.client.close()

    def paths(self, collection):
        """按页读取路径及论文 ID，避免取回向量和全文。"""
        paths = {}
        cursor = None
        while True:
            points, cursor = self.client.scroll(
                collection, offset=cursor, limit=512,
                with_payload=["path", "paper_id"], with_vectors=False
            )
            for point in points:
                paths[Path(point.payload["path"])] = point.payload.get("paper_id", point.id)
            if cursor is None:
                return paths

    def _write(self, collection, records, vectors):
        batch = np.asarray(vectors, dtype=np.float32)
        if batch.shape != (len(records), cfg.COLLECTIONS[collection]) or not np.isfinite(batch).all():
            raise ValueError(f"{collection} 的向量数量、维度或数值异常。")
        points = [models.PointStruct(id=str(uuid4()), vector=v.tolist(), payload=data)
                  for data, v in zip(records, batch)]
        self.client.upsert(collection, points=points)

    def add_paper(self, path, title, chunks, vectors):
        paper_id = str(uuid4())
        records = [dict(paper_id=paper_id, path=str(path), title=title,
                        page=c["page"], text=c["text"]) for c in chunks]
        self._write("papers", records, vectors)
        return paper_id

    def add_image(self, path, caption, vector):
        self._write("images", [{"path": str(path), "caption": caption}], [vector])

    def caption(self, path):
        points, _ = self.client.scroll("images", scroll_filter=_equals("path", path),
                                       limit=1, with_payload=["caption"], with_vectors=False)
        return points[0].payload["caption"] if points else None

    def update_paper_path(self, paper_id, target):
        self.client.set_payload("papers", payload={"path": str(target)},
                                points=_equals("paper_id", paper_id))

    def delete(self, collection, file_id):
        selector = _equals("paper_id", file_id) if collection == "papers" else [file_id]
        self.client.delete(collection, points_selector=selector)

    def count(self, collection):
        return self.client.count(collection, exact=True).count

    def search(self, collection, vector, limit):
        response = self.client.query_points(
            collection, query=np.asarray(vector).tolist(), limit=limit,
            with_payload=True, with_vectors=False
        )
        return [dict(hit.payload, score=hit.score) for hit in response.points]
