# 多模态机器学习作业一与二

本仓库统一提交多模态机器学习课程的作业一和作业二，两份作业分别保存在 `Experiment1/` 和 `Experiment2/` 中。

## 作业一 基于 CLIP 的噪声标签检测

使用预训练 CLIP ViT-B/32 计算图像与类别文本的余弦相似度，按最佳其他类别与原标签的相似度差值排序，自动输出 50 张图片的文件名及预测修正标签。

- [作业发布说明](Experiment1/README.md)，保留原始内容。
- [实验代码](Experiment1/detect_noisy_labels.py)与[依赖列表](Experiment1/requirements.txt)。
- [Word 实验报告](Experiment1/实验报告/实验一_基于CLIP的噪声标签检测_实验报告.docx)。
- [主要结果](Experiment1/results/noisy_labels.csv)：`filename` 和 `predicted_label` 两列。
- [完整排序](Experiment1/results/noise_ranking.csv)、[相似度矩阵](Experiment1/results/similarity_scores.csv)和[运行记录](Experiment1/results/run_summary.json)。

图片标注保存在 `Experiment1/experiment_1_infos.json`。原始图片目录 `Experiment1/Experiment1_Image/` 保留在本地，不上传到仓库；运行时需将图片放在该目录下。实验环境和方法见 Word 报告。

## 作业二 本地 AI 智能文献与图像管理助手

实现论文检索与分类归档、图文检索、图片描述及图片问答。

- [实验说明与报告](Experiment2/README.md)：环境配置、运行命令、实际结果和分析。
- [作业要求](Experiment2/Experiment2.md)。
- [程序入口](Experiment2/main.py)、[依赖列表](Experiment2/requirements.txt)与[模型下载脚本](Experiment2/scripts/download_models.py)。
- [运行截图与实验记录](Experiment2/docs/)。

模型权重、完整数据集、虚拟环境和本机索引保留在本地，不上传到仓库。数据与模型准备方法见作业二说明。

## 提交信息

- 仓库链接：<https://github.com/FrankQu37/Experiment1-and-2-MultimodalMachineLearning>。
- 邮件收件人：`26110193@bjtu.edu.cn`。
- 邮件命名格式：`姓名+学号+多模态机器学习大作业一、二`。
- 截止时间：1 月 10 日 24 点前。
