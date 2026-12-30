"""按 PDF 实际页序提取正文。分类只读前两页，全文索引才执行分块。"""
import re
import unicodedata

import pymupdf

import config as cfg

ABSTRACT = re.compile(r"(?im)^[ \t]*(?:abstract\b|摘要)[ \t.:：—-]*")
INTRO = re.compile(r"(?im)^[ \t]*(?:1\.?\s*)?(?:introduction\b|引言|绪论)")
REFERENCES = re.compile(r"(?im)^[ \t]*(?:\d+\.?[ \t]+)?(?:references|bibliography|参考文献)[ \t]*$")
APPENDIX = re.compile(r"(?im)^[ \t]*(?:appendix\b|appendices\b|supplementary material\b|附录)")


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?im)^arXiv:\d{4}\.\d+.*$", "", text)
    text = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text)
    return " ".join(text.split())


def _title(pdf, path):
    title = clean_text((pdf.metadata or {}).get("title") or "")
    if not title or title.lower().startswith(("untitled", "microsoft word")):
        return re.sub(r"\s*\[\d{4}\.\d+\]$", "", path.stem) or path.stem
    return title


def classification_text(path):
    with pymupdf.open(path) as pdf:
        title = _title(pdf, path)
        pages = [page.get_text() for page in pdf.pages(0, min(2, len(pdf)))]
    opening = "\n".join(pages)
    match = ABSTRACT.search(opening)
    if match:
        content = INTRO.split(opening[match.end():], maxsplit=1)[0]
    else:
        content = INTRO.split(opening, maxsplit=1)[0]
    abstract = clean_text(content)
    if len(abstract) < 100:
        abstract = clean_text(opening)
    if not abstract:
        raise ValueError("前两页缺少可读取的文字")
    return f"Title: {title}\nAbstract: {abstract}"


def read_paper(path, tokenizer):
    """用字符偏移截取原文，避免中文字符在 token 边界解码损坏。"""
    chunks = []
    in_references = False
    with pymupdf.open(path) as pdf:
        title = _title(pdf, path)
        for page in pdf:
            raw = page.get_text()
            if in_references:
                appendix = APPENDIX.search(raw)
                if not appendix:
                    continue
                raw = raw[appendix.start():]
                in_references = False
            refs = REFERENCES.search(raw)
            if refs:
                appendix = APPENDIX.search(raw, refs.end())
                raw = raw[:refs.start()] + (raw[appendix.start():] if appendix else "")
                in_references = not appendix
            text = clean_text(raw)
            if not text:
                continue
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            step = cfg.CHUNK_SIZE - cfg.CHUNK_OVERLAP
            for start in range(0, len(offsets), step):
                end = min(start + cfg.CHUNK_SIZE, len(offsets))
                piece = text[offsets[start][0]:offsets[end-1][1]]
                chunks.append({"page": page.number + 1, "text": piece})
                if end == len(offsets):
                    break
    if not chunks:
        raise ValueError("没有可索引的文字，请检查文件是否为扫描件")
    return title, chunks
