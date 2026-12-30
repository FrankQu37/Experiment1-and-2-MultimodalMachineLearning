# 本地 AI 智能文献与图像管理助手

**多模态大模型课程 · 实验二**

在本地论文库中用中文提问，可以找到英文论文中对应的原文和页码。给定一组研究方向，程序也能把 PDF 按内容移动到对应的目录。对于图片库，可以用中英文描述检索图片，查看自动生成的英文描述，或针对一张图片用英文提问。

本实验在 4 GB 显存的笔记本上完成。使用作业提供的 **50 篇论文和 128 张 COCO 图片**建立索引，所有推理均在本机完成。中文查询“Transformer 为什么使用多头注意力机制？”定位到 *Attention Is All You Need* 第 5 页。图片查询“白色花瓶里插着鲜花”也命中了对应照片，但第二条结果已经偏离主题，详见下方原图对照。

[环境配置](#环境配置) · [命令速查](#命令速查) · [运行结果](#运行结果) · [技术方案](#技术方案) · [设计实验](#设计实验) · [局限与复现](#局限与复现) · [实验附录](#实验附录)

## 环境配置

测试环境为 Windows、Python 3.12、PyTorch 2.10.0+cu126、Transformers 4.57.6 和 NVIDIA GeForce RTX 3050 Laptop GPU（4 GB）。以下 PowerShell 命令均在项目根目录运行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python scripts/download_models.py
python scripts/download_models.py --check
python main.py --help
```

- **安装依赖**　没有 CUDA 时，将 PyTorch 安装命令中的 `cu126` 换成 `cpu`。其他版本可查阅 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)。已有环境可直接激活，也可以用 `.\.venv\Scripts\python.exe` 代替 `python`。
- **准备模型**　[下载脚本](scripts/download_models.py) 从 Hugging Face 下载四个固定版本的模型到 `models/`，权重共约 4.9 GB。`--check` 仅在本地校验 SHA-256。准备完成后，八条业务命令都能离线运行。
- **准备数据**　按[作业附录](Experiment2.md)下载 PDF，放入 `data/papers/`。将 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 解压后，把 `images/train2017/` 下的图片放入 `data/images/`，无需标签。也可使用自己的目录。仓库只附下文展示的四张 COCO128 原图，不含完整数据、模型、虚拟环境和本机索引。

## 命令速查

统一入口为 `python main.py`，在其后追加下表中的子命令。每个子命令都有中文 `--help`。

| 子命令 | 功能 |
|---|---|
| `index_papers <目录>` | 递归导入 PDF，重复执行时同步新增与删除 |
| `index_images <目录>` | 递归导入 JPG、JPEG、PNG、WebP，保存图像向量与英文描述 |
| `search_paper <问题> [--top-k N] [--files-only]` | 检索论文，显示标题、重排分数、页码、路径及原文，也可以只输出路径 |
| `organize_papers <目录> --topics "主题一,主题二"` | 在指定目录内分类并移动 PDF，同步已入库文件的路径 |
| `add_paper <PDF> --topics "主题一,主题二"` | 把单篇论文移入 `data/papers/<主题>/`，自动建立或更新索引 |
| `search_image <描述> [--top-k N]` | 按图文相似度返回路径、分数和已有英文描述 |
| `caption_image <图片或目录>` | 单张或批量生成英文描述，优先复用已入库的描述 |
| `ask_image <图片> <英文问题>` | 直接读取原图，完成单轮英文问答，无需预先入库 |

两条搜索命令默认各返回 5 条结果。分类主题由使用者指定，可用中文或英文逗号分隔。**两条归档命令都会移动文件，执行前请确认目录或准备副本。** 同名文件自动追加序号，程序不提供预览和撤销。

## 运行结果

以下截图来自本机 Windows 终端会话。用 xterm.js 回放原始终端数据流并截图，保留命令、实际路径、模型加载提示和输出。检索使用完整参考库，文件移动使用独立的实验目录和论文副本。

### 建库与重复导入

```powershell
python main.py index_papers .\data\papers
python main.py index_images .\data\images
```

| 数据 | 首次导入 | 入库记录 | 重复导入 |
|---|---:|---:|---:|
| 论文 | 50 篇，1,672 页 | 2,992 个文本块 | 跳过 50 篇 |
| 图片 | 128 张 | 128 条向量和 128 段非空描述 | 跳过 128 张 |

首次导入没有失败项。再次执行相同命令时，没有新增或删除文件，也没有加载模型。核对 Qdrant 记录后，全部文件路径均可访问。

![重复同步论文库和图片库的终端输出](docs/results/sync.png)

### 论文检索与原文定位

```powershell
python main.py search_paper "Transformer 为什么使用多头注意力机制？" --top-k 2
```

第一条命中 *Attention Is All You Need* 第 5 页，重排分数为 0.9841。片段中出现了 “Multi-head attention allows the model to jointly attend …”，可以据此回到论文查看完整解释。第二条命中 DETR 第 20 页，附录同样介绍了多头注意力机制。

![中文问题检索英文论文，显示两个不同文件的命中页和片段](docs/results/papers.png)

只需要文件列表时，可以给英文查询加上 `--files-only`。

```powershell
python main.py search_paper "How do residual connections help deep networks?" --files-only --top-k 2
```

![英文残差连接查询的仅路径输出](docs/results/paths.png)

第一条是 ResNet 原论文，第二条 DeepSeek-V4 与问题的关联较弱。终端中仍能看到写入标准错误流的加载进度。若在命令末尾加上 `> papers.txt`，文件中只保留路径。

### 批量整理与单篇添加

为区分两条命令的行为，将 PPO、ResNet 和 Transformer 的副本放在 `demo/inbox/`，把 BERT 的副本单独放在 `demo/`。实验目录使用独立索引，初始的 `data/papers/` 为空。前后两张目录截图均用 Windows 的 `tree /F /A` 查看，`more +2` 跳过卷名和序列号。

**整理前**

![整理前的目录，三篇论文混放，BERT 单独存放，目标论文库为空](docs/results/before.png)

**执行分类**

```powershell
python main.py organize_papers demo\inbox --topics "Computer Vision,Natural Language Processing,Reinforcement Learning"
python main.py add_paper demo\BERT.pdf --topics "Computer Vision,Natural Language Processing,Reinforcement Learning"
```

![终端显示四篇论文的主题相似度、移动目标和成功数量](docs/results/archive.png)

**整理后**

![整理后在原目录生成三个主题文件夹，BERT 进入项目论文库](docs/results/after.png)

PPO、ResNet 和 Transformer 分别进入强化学习、计算机视觉和自然语言处理目录。BERT 与 Transformer 同属自然语言处理，但 BERT 由 `add_paper` 加入项目论文库。此时独立索引中只有 BERT，共 33 个文本块。随后用 `index_papers` 导入整理后的目录，程序递归找到三篇论文。再用 `index_images` 导入下节展示的四张图片，可以看到逐张生成描述的过程。

```powershell
python main.py index_papers demo\inbox
python main.py index_images data\images
```

![独立演示库新增三篇论文及四张图片的建库过程](docs/results/build.png)

### 以文搜图与图片问答

**中文检索**　查询“白色花瓶里插着鲜花”，返回两张图片。

```powershell
python main.py search_image "白色花瓶里插着鲜花" --top-k 2
```

![以文搜图的两条结果，显示相似度、文件名及入库时生成的描述](docs/results/images.png)

| 第 1 名 · `000000000030.jpg` · 0.1269 | 第 2 名 · `000000000562.jpg` · 0.0435 |
|:---:|:---:|
| <img src="docs/results/000000000030.jpg" alt="白色花瓶里插着鲜花" height="225"> | <img src="docs/results/000000000562.jpg" alt="玻璃杯里装着牙刷" height="225"> |

第一张同时满足白色花瓶和鲜花两个条件。第二张只有容器和插入其中的物品，实际是牙刷杯。这说明指定返回两条时，第二条即使分数较低也会显示。

**英文检索**　用 `two giraffes` 查询，首条命中 `000000000072.jpg`，相似度为 0.1415。原图中能看到前后两只长颈鹿。

```powershell
python main.py search_image "two giraffes" --top-k 1
```

![英文搜索 two giraffes 的命令、图片路径和描述](docs/results/giraffes.png)

<img src="docs/results/000000000072.jpg" alt="树林中的两只长颈鹿" width="285">

**图片描述与问答**　对同一张小狗照片先查看已有描述，再询问它趴在什么上面。

<img src="docs/results/000000000042.jpg" alt="小狗趴在鞋架上的鞋子上" width="440">

```powershell
python main.py caption_image .\data\images\000000000042.jpg
python main.py ask_image .\data\images\000000000042.jpg "What is the dog lying on?"
```

![同一张照片的英文描述和问答输出](docs/results/qa.png)

描述提到了鞋架、小狗和鞋子。针对物体之间的关系提问后，模型回答 “The dog is on shoes.”，与原图相符。把 `caption_image` 的文件参数替换成目录，如 `python main.py caption_image .\data\images`，即可批量查看描述。

## 技术方案

### 模型与数据流

| 任务 | 本地模型或工具 | 处理方法 |
|---|---|---|
| 论文解析 | PyMuPDF | 按 PDF 物理页提取原文，页码从 1 开始。优先使用有效的标题元数据，缺失时回退到文件名 |
| 论文向量与分类 | Qwen3-Embedding-0.6B | 每个文本块生成 1,024 维向量。分类时单独编码主题和论文标题、摘要 |
| 论文重排 | Qwen3-Reranker-0.6B | 对问题与候选片段逐对打分，按模型在 yes/no 中给 yes 的相对权重排序 |
| 图文检索 | SigLIP2-base-patch16-224 | 每批编码 8 张图，将图片与中英文查询映射到同一个 768 维向量空间 |
| 图片描述与问答 | SmolVLM-500M-Instruct | 描述最长边设为 512 像素，最多生成 48 tokens。问答采用 2,048 像素和 64 tokens |
| 持久化 | Qdrant 本地模式 | 在 `.index/qdrant/` 保存 `papers` 和 `images` 两个集合，按余弦相似度检索 |

**论文检索**　按页清洗文本，识别参考文献标题后跳过该节，遇到附录标题时恢复。每块最多 512 tokens，相邻块重叠 64 tokens，每批编码 4 块。每条记录保存论文 ID、标题、路径、页码和完整文本块。搜索先取 30 个候选块，每篇只保留余弦相似度最高的一块，再对前 10 篇论文重排。去重后候选不足时扩大召回范围，若 `--top-k` 超过 10，也相应扩大重排范围。终端每篇最多展示 200 个字符。

**论文分类**　从前两页提取摘要，提取失败时使用开篇正文。标题与摘要合计输入上限为 1,024 tokens。给用户提供的每个主题加上检索指令，再与论文向量计算余弦相似度。每篇只选一个主题，最高分低于 0.38 则放入 `Uncategorized/`。文件移动成功后才更新索引。

**图片检索**　导入时将图像向量、路径和英文描述保存在同一条记录里。查询时只需用 SigLIP2 编码文字并检索图像向量。描述只用于展示，不参与排名，因此生成描述中的错误不会直接改变检索顺序。图片问答读取原图。

**资源管理**　每条命令按需加载模型，执行完毕后退出。CUDA 优先使用 BF16，不支持时使用 FP16。无 CUDA 时自动改用 CPU 和 FP32。两个模型可以同时驻留显存，按顺序推理。

### 项目结构

| 文件 | 职责 |
|---|---|
| [main.py](main.py) | 解析参数、分发八条命令，统一中文帮助和退出状态 |
| [config.py](config.py) | 设置路径、分块长度、输入上限和分类阈值 |
| [src/models.py](src/models.py) | 加载四个本地模型，封装编码、重排和生成 |
| [src/database.py](src/database.py) | 管理 Qdrant 集合，执行查询、写入、路径更新和删除 |
| [src/pdf_parser.py](src/pdf_parser.py) | 提取标题、摘要与分页正文，清洗和分块 |
| [src/paper_manager.py](src/paper_manager.py) | 管理论文导入、搜索、单篇添加及批量整理 |
| [src/image_manager.py](src/image_manager.py) | 管理图片导入、检索、描述与问答 |
| [src/utils.py](src/utils.py) | 扫描目录、比较路径并处理同名文件 |

## 设计实验

模型选型阶段用 50 篇论文的英文摘要或开篇段落测试检索，用标题和摘要测试分类，并在 128 张 COCO 图片上比较图文检索结果。前文的[运行结果](#运行结果)使用全文分块索引。两组实验的检索单元不同，因此分别分析排名和耗时。

### 显存与分块长度

[模型运行验证.md](docs/模型运行验证.md#运行开销) 记录了单条文本在不同输入长度下的推理开销。以下耗时取预热后三次运行的中位数。

| 输入长度 | 单条耗时 | PyTorch 峰值分配 |
|---:|---:|---:|
| 512 tokens | 0.116 秒 | 1,209 MiB |
| 1,024 tokens | 0.307 秒 | 1,347 MiB |
| 2,048 tokens | 0.929 秒 | 1,846 MiB |
| 4,096 tokens | 3.256 秒 | 3,731 MiB |

输入从 512 增至 4,096 tokens 时，单条耗时增加到约 28 倍，整卡最低只剩 55 MiB 可用。为给批量编码留出显存，全文索引采用 512 tokens 分块，相邻块重叠 64 tokens，以减少切分对上下文的影响。

另一次双模型测试记录的是整卡采样峰值。两个 Qwen 模型同时驻留、依次推理时为 2,599 MiB，图像编码和描述为 1,895 MiB，追加高分辨率问答后为 2,353 MiB。这些结果支持按任务顺序运行两个模型，未测试并发推理。

### 跨语言检索与重排

[初检记录](docs/模型运行验证.md#论文语义检索)中，50 篇摘要共用 3.35 秒完成编码。对深层网络退化问题，中、英文查询都将 ResNet 排在首位，余弦相似度分别为 0.5382 和 0.6018。两种语言的查询可以共用英文论文索引。

从每个问题的初检结果中取前 10 篇摘要重排，模型预热后每组耗时约 0.69 至 0.87 秒。[逐条重排记录](docs/模型运行验证.md#逐条重排记录)展示了排名变化和各候选分数。

| 查询主题 | 初检前两名 | 重排前两名 |
|---|---|---|
| 开源视觉语言动作模型控制机器人 | RT-2、OpenVLA | OpenVLA、RT-2 |
| 限制新旧策略差异以稳定强化学习训练 | PPO、SAC | SAC、PPO |

第一组中，OpenVLA 更贴合“开源”这一条件。第二组中，直接约束策略更新幅度的 PPO 却退到了第二位。因此论文检索保留重排，同时提供命中原文和页码，供读者核对。重排分数反映模型在 yes/no 两个选项间的偏好，不能当作正确率。

### 分类指令与候选主题

[论文分类验证.md](docs/论文分类验证.md) 对同一批 50 篇论文比较了三种方法。每种方法均计算 18 个主题的匹配分，再分成英文六类、中文六类、三个英文缩写和三个视觉子领域四组。下表的一致数只统计英文六类，推理耗时覆盖全部四组，不含初始化。

| 方法 | 首选主题与参考分组一致 | 推理耗时 |
|---|---:|---:|
| Embedding 配检索指令 | 41 / 50 | 4.82 秒 |
| Embedding 配分类指令 | 30 / 50 | 4.17 秒 |
| Reranker 配分类指令 | 31 / 50 | 50.53 秒 |

把研究方向当作查询，检索以该方向为主要贡献的论文，比直接要求同一个 Embedding 模型判断类别多匹配了 11 篇，耗时只增加 0.65 秒。Reranker 逐对判断的耗时约为检索指令方案的 10.5 倍，匹配篇数也更少。因此自动归档只使用 Embedding 配检索指令。

[逐篇结果](docs/论文分类验证.md#英文六类对照)也显示了参考分组的局限。例如，DeepSeek-R1 在作业附录中列入自然语言处理组，检索指令却将它归入强化学习，这与论文的训练方法有关。参考分组按附录顺序整理，没有官方标签，实验也未启用待分类阈值，因此 41 / 50 只表示与该分组的一致程度。

候选主题还会影响实际归档。Mask R-CNN 在英文六类中对 Computer Vision 得分 0.487，在缩写组三类中对 CV 得分 0.368。按当前 0.38 阈值，后者会进入待分类目录。若只提供目标检测、图像分割和图像分类，BERT 的最高分也只有 0.363，此时阈值恰好避免把它归入目标检测。这两个例子说明，阈值可以减少强行归类，也可能漏掉相关论文。使用时宜给出完整且覆盖材料的主题名称。

### 图片编码批量与中英文搜图

[以文搜图记录](docs/模型运行验证.md#以文搜图)显示，SigLIP2 对 128 张图逐张编码需要 3.15 秒，每批 8 张只需 1.34 秒，八条测试查询的前五名顺序均未改变。因此图片导入采用每批 8 张。这里的耗时只覆盖图像编码，完整导入还要逐张生成描述。

“白色花瓶里插着鲜花”和 “Flowers in a white vase” 都将图片 30 排在第一位。查询小狗趴在鞋子上时，中文查询将鞋旁的猫（575）排在小狗（42）之前，两者仅差 0.0005。英文查询则将小狗排在首位。相近分数下，查看前几张候选图比只看第一名更可靠。

### 图片分辨率与问答细节

使用上文的小狗照片和相同英文问题，SmolVLM 在最长边设置为 512 和 1,024 像素时只回答了白色物体，设为 2,048 像素时识别出鞋子。批量描述采用较小尺寸以控制耗时，单张问答使用较大尺寸。这个样例只能说明部分问题依赖局部细节。

## 局限与复现

- **文件同步**　程序仅比较本次扫描目录内的文件路径。新增文件入库，删除文件清除对应记录，扫描失败时保留原有索引。同路径替换内容不会自动刷新。需要更新时可先移出文件、同步一次，再移回并重新导入。
- **文本提取**　扫描件需要先做 OCR。双栏、特殊章节标题等排版可能影响阅读顺序或参考文献识别。页码按 PDF 的实际页序计算，可能与印刷页码不同。
- **本地运行**　Qdrant 本地模式下，同一个索引目录一次只运行一条读写命令。每次执行涉及推理的命令都需要等待模型加载。完整数据集在 CUDA 上验证，另在禁用 CUDA 后分别验证了四个模型的 CPU 推理。
- **回归测试**　运行 `python -m unittest discover -s tests -v`。六项测试覆盖目录范围、同名保护、PDF 分页分块、候选去重与索引更新、图片缓存与删除、空库输出。测试只操作临时文件，无需模型权重。

## 实验附录

两份原始实验记录保存在项目根目录下的 `docs/` 文件夹中。点击文件名可查看完整表格。

| 附录 | 原始记录 | 存放位置 | 内容 |
|---|---|---|---|
| A | [模型运行验证.md](docs/模型运行验证.md) | `docs/模型运行验证.md` | 三个模型的运行开销、论文初检与重排、主题匹配、图文检索前五名 |
| B | [论文分类验证.md](docs/论文分类验证.md) | `docs/论文分类验证.md` | 两种指令原文、三种方法的开销、50 篇论文在四组候选主题下的分类明细 |

附录 A 的开销数据来自三个模型分别运行的测试。双模型显存和 SmolVLM 分辨率对照另在正文的[设计实验](#设计实验)中说明。

### 复现实验

以下五个脚本保留了选型时的实验流程。它们直接读取本地权重和样本，结果打印到终端，不修改文件或写入 Qdrant。使用 `main.py` 时无需先运行这些脚本。

| 实验 | 脚本 | 对应记录 |
|---|---|---|
| 摘要检索、主题匹配与输入长度对显存的影响 | [probe_papers.py](scripts/probe_papers.py) | 附录 A |
| 对照摘要和 Transformer 原文段落的重排前后名次 | [probe_rerank.py](scripts/probe_rerank.py) | 附录 A |
| 对比每批 1 张和 8 张的编码耗时及中英文搜图结果 | [probe_siglip.py](scripts/probe_siglip.py) | 附录 A |
| 比较三种分类方法在四组主题上的得分 | [probe_classification.py](scripts/probe_classification.py) | 附录 B |
| 比较 SmolVLM 在三种输入尺寸下的描述和问答 | [probe_vqa.py](scripts/probe_vqa.py) | 正文「图片分辨率与问答细节」 |

按[环境配置](#环境配置)准备权重和参考数据。论文实验使用附录中的 50 篇 PDF，文件名以方括号中的 arXiv 编号结尾，例如 `Attention Is All You Need [1706.03762].pdf`。图片实验使用 COCO128 原始数字文件名。完整实验需要支持 BF16 的 NVIDIA GPU、CUDA 版 PyTorch 和 `nvidia-smi`，主程序仍可在 CPU 上运行。

在项目根目录按需逐条执行。第一条仅检查摘要提取。第二条包含 4,096 tokens 的显存压力测试，4 GB 显卡运行时应避免同时执行其他推理任务。

```powershell
python scripts/probe_papers.py check
python scripts/probe_papers.py
python scripts/probe_rerank.py
python scripts/probe_siglip.py
python scripts/probe_classification.py
python scripts/probe_vqa.py --edge 512
python scripts/probe_vqa.py --edge 1024
python scripts/probe_vqa.py --edge 2048
```

分类脚本输出每篇论文对 18 个主题的原始得分，顺序见脚本中的 `GROUPS`。分别在每组内取最高分，即可与附录 B 的首选主题核对。双模型同时驻留显存的测试使用临时命令完成，没有单独的复现脚本。
