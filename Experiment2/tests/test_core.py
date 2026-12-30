"""不需要模型权重的回归测试。只在临时目录内操作文件。"""
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

import config
from main import main
from src.database import VectorDatabase
from src.paper_manager import _candidates
from src.pdf_parser import read_paper
from src.utils import archive, changes, parse_topics, scan_files


class CoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_scope(self):
        folder = self.root / "论文"
        folder.mkdir()
        new = folder / "新文件.PDF"
        new.touch()
        deleted = folder / "旧文件.pdf"
        outside = self.root / "论文副本" / "保留.pdf"
        root, files = scan_files(folder, {".pdf"})
        self.assertEqual(changes(root, files, [deleted, outside]), ([new], [deleted]))
        with self.assertRaises(FileNotFoundError):
            scan_files(folder / "不存在", {".pdf"})

    def test_archive(self):
        self.assertEqual(parse_topics("CV，NLP, CV"), ["CV", "NLP"])
        for invalid in ["../其他", "..", "CV/分类", ","]:
            with self.assertRaises(ValueError):
                parse_topics(invalid)
        source = self.root / "A.pdf"
        source.write_bytes(b"first")
        first = archive(source, self.root, "CV")
        source.write_bytes(b"second")
        second = archive(source, self.root, "CV")
        self.assertEqual(first.read_bytes(), b"first")
        self.assertEqual(second.read_bytes(), b"second")
        self.assertEqual(archive(second, self.root, "CV"), second)

    def test_pdf_pages_and_overlap(self):
        # 用逐字符偏移替代分词器，检查分页、重叠和附录恢复。
        def offsets(text, **kwargs):
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

        path = self.root / "paper.pdf"
        with pymupdf.open() as pdf:
            for line in ("abcdefghijk", "References\nignored", "Appendix A\nextra"):
                page = pdf.new_page()
                page.insert_text((72, 72), line)
            pdf.save(path)
        with patch.object(config, "CHUNK_SIZE", 8), patch.object(config, "CHUNK_OVERLAP", 2):
            title, chunks = read_paper(path, offsets)
        self.assertEqual(title, "paper")
        self.assertEqual([c["page"] for c in chunks], [1, 1, 3, 3, 3])
        self.assertEqual([c["text"] for c in chunks[:2]], ["abcdefgh", "ghijk"])
        self.assertTrue(chunks[-1]["text"].endswith("tra"))

    def test_multi_page_and_sync(self):
        db_path = self.root / "db"
        vector = np.ones(1024)
        target = self.root / "CV" / "A.pdf"
        with VectorDatabase(db_path) as db:
            chunks = [{"page": i+1, "text": "文本"} for i in range(31)]
            key = db.add_paper(self.root / "A.pdf", "A", chunks, [vector]*31)
            db.add_paper(self.root / "B.pdf", "B", chunks[:1], [-vector])
            db.update_paper_path(key, target)
        with VectorDatabase(db_path) as db:
            results = _candidates(db, vector, db.count("papers"), 2)
            self.assertEqual([r["title"] for r in results], ["A", "B"])
            self.assertEqual(results[0]["path"], str(target))
            self.assertEqual(len(db.paths("papers")), 2)
            db.delete("papers", key)
            self.assertEqual(db.count("papers"), 1)

    def test_cached_caption_and_deletion(self):
        file = self.root / "示例.jpg"
        file.touch()
        with patch.object(config, "DB_DIR", self.root / "db"):
            with VectorDatabase() as db:
                db.add_image(file, "A white vase.", np.ones(768))
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["caption_image", str(file)]), 0)
                self.assertEqual(main(["index_images", str(self.root)]), 0)
                file.unlink()
                self.assertEqual(main(["index_images", str(self.root)]), 0)
            self.assertIn("A white vase.", output.getvalue())
            with VectorDatabase() as db:
                self.assertEqual(db.count("images"), 0)

    def test_empty_library(self):
        out = io.StringIO()
        with patch.object(config, "DB_DIR", self.root / "db"), redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["search_paper", "注意力", "--files-only"]), 0)
        self.assertEqual(out.getvalue(), "")
