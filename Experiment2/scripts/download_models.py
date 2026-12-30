"""校验四个本地模型，从 Hugging Face 的指定版本补齐缺失或损坏的文件。"""
import argparse
import hashlib
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
SOURCES = {
    "SmolVLM-500M-Instruct": ("HuggingFaceTB/SmolVLM-500M-Instruct", "753c1752602b5e739af7a7fa6947a635051897a3"),
    "Qwen3-Embedding-0.6B": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "siglip2-base-patch16-224": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
    "Qwen3-Reranker-0.6B": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
}
SHA256 = {
    "Qwen3-Embedding-0.6B/1_Pooling/config.json": "37bf193fa101f19101bfad9c31d3eb0f786e247b7b1e5cb7f007d730eed1ddbd",
    "Qwen3-Embedding-0.6B/config_sentence_transformers.json": "10667c72ddb772627bf1780cb7f86af8e2ae0032b8c243c731172064105c6961",
    "Qwen3-Embedding-0.6B/config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
    "Qwen3-Embedding-0.6B/generation_config.json": "28396d421a2108acce96383f6a7de78008f7f1b17f807958f3c14c51dbfb65fb",
    "Qwen3-Embedding-0.6B/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "Qwen3-Embedding-0.6B/model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
    "Qwen3-Embedding-0.6B/modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "Qwen3-Embedding-0.6B/README.md": "c34d9b7e5a267ad3fdd13227a253686bc90844ff4744a2a6a86c7c905e3d06f3",
    "Qwen3-Embedding-0.6B/tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "Qwen3-Embedding-0.6B/tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    "Qwen3-Embedding-0.6B/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "siglip2-base-patch16-224/config.json": "fe8b5fe6d5734360678fd71c11c21e1ea3364bd8598d34295d9206335973ffd7",
    "siglip2-base-patch16-224/model.safetensors": "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b",
    "siglip2-base-patch16-224/preprocessor_config.json": "9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc",
    "siglip2-base-patch16-224/README.md": "39ac3705d62af9ffa1a14675b8ccb220a75f2d81acd530e564a3b1e3dfe418d8",
    "siglip2-base-patch16-224/special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
    "siglip2-base-patch16-224/tokenizer_config.json": "14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8",
    "siglip2-base-patch16-224/tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    "siglip2-base-patch16-224/tokenizer.model": "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
    "SmolVLM-500M-Instruct/added_tokens.json": "74135b8664b56088c0006f1c8e848d79a8eba003411f72ebf1dc2ee96227be3a",
    "SmolVLM-500M-Instruct/chat_template.json": "12462caec000542ca1bb73cd0ba25aaf320d90335fc46731fa6a8355ea34bd26",
    "SmolVLM-500M-Instruct/config.json": "daacbbca6af3c34e50466c72aed2df4553a08084f6a0551d4ae420a241cb66c6",
    "SmolVLM-500M-Instruct/generation_config.json": "067a2a54e5f87162ecac6e0e911cc4665fc8f7f3324794ecbac0f76badb56636",
    "SmolVLM-500M-Instruct/merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "SmolVLM-500M-Instruct/model.safetensors": "d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2",
    "SmolVLM-500M-Instruct/preprocessor_config.json": "6cb6e36d6fcb88ca1502c4a26750715dc3e7dedddc9a8f17b27d8d167d1457e7",
    "SmolVLM-500M-Instruct/processor_config.json": "e7bff42da73ae9eec9042ef20e066e11f1ee20f025358ff79131e3c0fb549b46",
    "SmolVLM-500M-Instruct/README.md": "8465c1a46b0db5d5d0d0945df04032d1b405bb2fa12cdab3da1652bd75fca4b9",
    "SmolVLM-500M-Instruct/special_tokens_map.json": "aa0ff906077086dfa9734a7f97f68c825877a48f9468807be65504495cdeef09",
    "SmolVLM-500M-Instruct/tokenizer_config.json": "8a68fb58021bc3df79d70f3d5fa79d2e709083872be1f6965cc9bcd12f3ba66a",
    "SmolVLM-500M-Instruct/tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
    "SmolVLM-500M-Instruct/vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    "Qwen3-Reranker-0.6B/config_sentence_transformers.json": "6a153d6696f78fd588c1c728967f0b773ea869d3c6028f151ce71ebe49140762",
    "Qwen3-Reranker-0.6B/config.json": "d479c427a9ca5295218063d4f9aca4f297ab4ac27487cca7af42c84643d51ef0",
    "Qwen3-Reranker-0.6B/generation_config.json": "81051cd3f6e77013827148d0b8a6ead93f8ac390d5ab805f849199f0af6a08db",
    "Qwen3-Reranker-0.6B/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "Qwen3-Reranker-0.6B/model.safetensors": "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b",
    "Qwen3-Reranker-0.6B/modules.json": "6f13b6b4a89e577b591b2077bca40c67c26541a6740a8809267cb474f90806a9",
    "Qwen3-Reranker-0.6B/README.md": "5bba8c734f6dd3ae48317b4139317e45a7fce48fc55e15670b23a0dd15492ab6",
    "Qwen3-Reranker-0.6B/sentence_bert_config.json": "3234ebd224d492cbe8d55d5ec80a3f408451c4db3005bafb64fe1c51c763e01e",
    "Qwen3-Reranker-0.6B/tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "Qwen3-Reranker-0.6B/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "Qwen3-Reranker-0.6B/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def valid(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(2**20):
            digest.update(block)
    return digest.hexdigest() == expected


def ensure_models(*, check_only: bool):
    downloaded = 0
    for relative, expected in SHA256.items():
        path = MODELS / relative
        if valid(path, expected):
            continue
        if check_only:
            raise SystemExit(f"文件缺失或校验失败：{path}")
        from huggingface_hub import hf_hub_download

        model, filename = relative.split("/", 1)
        repo, revision = SOURCES[model]
        print(f"下载 {relative}", flush=True)
        hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                        local_dir=MODELS / model, force_download=path.exists())
        if not valid(path, expected):
            raise SystemExit(f"下载后 SHA-256 校验失败：{path}")
        downloaded += 1
    print(f"{len(SOURCES)} 个模型的 SHA-256 校验通过，共 {len(SHA256)} 个文件，本次下载 {downloaded} 个。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("-h", "--help", action="help", help="显示使用说明")
    parser.add_argument("--check", action="store_true", help="只校验本地文件，不下载")
    # 旧命令仍然有效，重排模型现已默认包含。
    parser.add_argument("--with-reranker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    ensure_models(check_only=args.check)


if __name__ == "__main__":
    main()
