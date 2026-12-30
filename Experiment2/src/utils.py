"""文件扫描、路径比较与安全归档。"""
import os
import re
import shutil
import sys
from pathlib import Path


def progress(message: str):
    """进度和提示与可重定向的查询结果分开输出。"""
    print(message, file=sys.stderr, flush=True)


def require_file(path, extensions):
    path = Path(path).expanduser()
    if not path.is_file() or path.suffix.lower() not in extensions:
        raise ValueError(f"文件不存在或格式不支持：{path}")
    return path.resolve()


def scan_files(directory, extensions):
    """先完整扫描再做同步。遇到无权限目录时中止，避免误删索引。"""
    directory = Path(directory).expanduser()
    try:
        root = directory.resolve(strict=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"目录不存在：{directory}") from None
    if not root.is_dir():
        raise NotADirectoryError(f"需要一个目录：{root}")

    def fail(error):
        raise error

    files = set()
    for base, dirs, names in os.walk(root, onerror=fail):
        # 不跟随链接进入目录以外的文件夹。
        dirs[:] = [d for d in dirs if not (Path(base) / d).is_symlink()
                   and not getattr(os.path, "isjunction", lambda p: False)(Path(base) / d)]
        for name in names:
            file = Path(base) / name
            if file.suffix.lower() in extensions and not file.is_symlink():
                file.stat()
                if file.is_file():
                    files.add(file)
    return root, files


def changes(root, files, indexed):
    """只在用户指定的目录内比较路径，忽略同路径的内容修改。"""
    previous = {path for path in indexed if path.is_relative_to(root)}
    return sorted(files - previous), sorted(previous - files)


def parse_topics(value):
    topics = list(dict.fromkeys(t.strip() for t in re.split("[,，]", value) if t.strip()))
    if not topics:
        raise ValueError("请通过 --topics 指定至少一个分类主题。")
    for name in topics:
        reserved = os.path.isreserved(name) if hasattr(os.path, "isreserved") else Path(name).is_reserved()
        if (name in {".", ".."} or name.endswith(".") or reserved
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)):
            raise ValueError(f"主题不能用作文件夹名称：{name}")
    return topics


def archive(source: Path, root: Path, topic: str) -> Path:
    """归档到单层主题目录。同名时添加序号，确认复制成功后才删除原文件。"""
    root = root.resolve()
    directory = root / topic
    if directory.resolve() != directory or directory.parent != root:
        raise ValueError(f"归档目录无效：{directory}")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.name
    if target == source:
        return source

    number = 1
    while True:
        try:
            output = target.open("xb")
            break
        except FileExistsError:
            target = directory / f"{source.stem} ({number}){source.suffix}"
            number += 1
    try:
        with output, source.open("rb") as original:
            shutil.copyfileobj(original, output)
        shutil.copystat(source, target)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    source.unlink()
    return target
