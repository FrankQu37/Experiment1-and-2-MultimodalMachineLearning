"""本地 AI 智能文献与图像管理助手"""
import argparse
import sys

import config as cfg


class Parser(argparse.ArgumentParser):
    """保留 argparse 的校验功能，命令行帮助及常见报错使用中文。"""

    def __init__(self, **kwargs):
        super().__init__(add_help=False, allow_abbrev=False, **kwargs)
        self._positionals.title = "位置参数"
        self._optionals.title = "选项"
        self.add_argument("-h", "--help", action="help", help="显示帮助并退出")

    def format_help(self):
        return super().format_help().replace("usage: ", "用法：", 1)

    def error(self, message):
        if "invalid choice" in message:
            message = "命令无效，请使用 python main.py --help 查看可用命令。"
        elif "required:" in message:
            message = "缺少必填参数：" + message.split("required:", 1)[1].strip()
        elif message.startswith("unrecognized arguments:"):
            message = message.replace("unrecognized arguments:", "无法识别的参数：")
        message = message.replace("expected one argument", "缺少参数值").replace("argument ", "参数 ")
        self.exit(2, self.format_usage().replace("usage: ", "用法：", 1) + f"参数错误：{message}\n")


def positive(value):
    try:
        number = int(value)
        if number > 0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("结果数量必须为正整数")


def build_parser():
    parser = Parser(prog="python main.py", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, title="可用命令", metavar="命令")
    specs = [
        ("index_papers", "导入或同步论文库", "directory", "论文目录"),
        ("add_paper", "分类并添加一篇论文到项目文献库", "path", "PDF文件"),
        ("organize_papers", "在指定目录内批量分类并移动论文", "directory", "论文目录"),
        ("search_paper", "语义检索论文并返回原文片段", "query", "查询内容"),
        ("index_images", "导入或同步图片库并生成英文描述", "directory", "图片目录"),
        ("search_image", "用中文或英文描述搜索图片", "query", "查询内容"),
        ("caption_image", "生成一张或多张图片的英文描述", "path", "图片或目录"),
        ("ask_image", "针对一张图片进行英文问答", "path", "图片文件"),
    ]
    for name, help_text, field, label in specs:
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument(field, metavar=label)
        if name in ("add_paper", "organize_papers"):
            cmd.add_argument("--topics", required=True, metavar="主题", help="以逗号分隔，例如 CV,NLP,RL")
        if name.startswith("search_"):
            cmd.add_argument("--top-k", type=positive, default=cfg.DEFAULT_TOP_K, metavar="N",
                             help="返回结果数量，默认 %(default)s")
        if name == "search_paper":
            cmd.add_argument("--files-only", action="store_true", help="仅输出文件路径")
        if name == "ask_image":
            cmd.add_argument("question", metavar="英文问题")
    return parser


def main(argv=None):
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if any(isinstance(v, str) and not v.strip() for v in args.values()):
        parser.error("目录、文件名、查询及主题均不能为空。")
    try:
        if "paper" in command:
            from src import paper_manager as manager
        else:
            from src import image_manager as manager
        return getattr(manager, command)(**args) or 0
    except KeyboardInterrupt:
        print("操作已中止。", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"执行失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # Windows 重定向时也保留中文和包含特殊字符的文件名。
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
