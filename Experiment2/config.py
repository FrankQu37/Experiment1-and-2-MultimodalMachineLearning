"""项目配置。所有内部路径均以项目目录为基准。"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
PAPER_LIBRARY_DIR = ROOT_DIR / "data" / "papers"
DB_DIR = ROOT_DIR / ".index" / "qdrant"

EMBEDDING = "Qwen3-Embedding-0.6B"
RERANKER = "Qwen3-Reranker-0.6B"
SIGLIP = "siglip2-base-patch16-224"
SMOLVLM = "SmolVLM-500M-Instruct"

COLLECTIONS = {"papers": 1024, "images": 768}
PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
EMBEDDING_BATCH_SIZE = 4
QUERY_LIMIT = 512
RERANK_LIMIT = 1024
CLASSIFICATION_LIMIT = 1024
CLASSIFICATION_THRESHOLD = 0.38
UNCATEGORIZED_DIR = "Uncategorized"

DEFAULT_TOP_K = 5
CANDIDATE_K = 30
RERANK_K = 10
SNIPPET_LENGTH = 200

IMAGE_BATCH_SIZE = 8
CAPTION_IMAGE_SIZE = 512
VQA_IMAGE_SIZE = 2048
CAPTION_MAX_TOKENS = 48
VQA_MAX_TOKENS = 64
