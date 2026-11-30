# Amazon 食品评论情感分类

给定一条食品评论的标题和正文，能否判断消费者给的是好评、中评还是差评？本项目在 Amazon Fine Food Reviews 上对比七种模型，并检验两个影响模型选型的问题：训练集出现过的文本会把测试成绩抬高多少，以及多少评论需要交给 BERT 复核。

[阅读论文（PDF）](paper/amazon-food-review-sentiment.pdf) · [论文与复现指标对照](results/comparison.csv) · [级联阈值实验](results/cascade/sweep_full_test.csv)

## 七种模型在同一批评论上的表现

原始数据有 568,454 条评论。清洗后保留 566,937 条，按星级映射为负面（1–2 星）、中性（3 星）和正面（4–5 星）。正面约占 78%，因此同时报告准确率和对三类赋予相同权重的 Macro-F1。

| 模型 | 完整测试集 Accuracy | 完整测试集 Macro-F1 | 排除训练集同文后的 Macro-F1 |
| --- | ---: | ---: | ---: |
| VADER | 0.8011 | 0.5360 | 0.5344 |
| TF-IDF + ComplementNB | 0.8361 | 0.6357 | 0.6215 |
| TF-IDF + 逻辑回归 | 0.8581 | 0.7336 | 0.6942 |
| TF-IDF + 线性 SVM | 0.8942 | 0.7588 | 0.7165 |
| TF-IDF + LightGBM | 0.9129 | 0.7706 | 0.6871 |
| TextCNN | 0.8748 | 0.7575 | 0.6909 |
| BERT-base-uncased | **0.9404** | **0.8497** | **0.7773** |

按商品、用户和清洗后的正文联合去重后，不同商品或用户名下仍可能出现相同评论。测试集共 56,694 条，其中 21,917 条（38.7%）的标题和正文拼接后与训练集文本完全相同。排除这些评论后，剩余 34,777 条，BERT 仍然领先，SVM 的 Macro-F1 则超过了 LightGBM。[数据统计](results/data.json) · [各模型逐条预测与分类别指标](results/full)

## 让多少评论进入 BERT

SVM 先为每条评论打分。对于预测为好评的评论，若最高类别分数与次高分数之差达到阈值，直接采用 SVM 的预测。其余评论交给 BERT。下表中的 q 是 SVM 预测为好评的评论中，用来设置分数差阈值的分位数。

| 完整测试集方案 | 交给 BERT 的比例 | Macro-F1 | 负面 F1 | 毫秒/条 |
| --- | ---: | ---: | ---: | ---: |
| 全量 BERT | 100% | 0.8497 | 0.8921 | 0.683 |
| 级联，q = 0.10 | 31.8% | 0.8483 | 0.8911 | 0.249 |
| 级联，q = 0.20 | 39.4% | 0.8498 | 0.8921 | 0.301 |

延迟由 SVM 全量批处理耗时加上按转交比例折算的 BERT 批处理耗时估计。脚本在同一测试集上扫描阈值，并在负面 F1 距全量 BERT 不超过 0.002 的候选点中选择转交比例最低的一档。表中数字用于描述这次离线实验，部署效果还需固定阈值后在独立数据上测量。[级联实现](cascade.py) · [排除训练集同文后的扫描结果](results/cascade/sweep_dedup_test.csv)

## 复现实验

使用 Python 3.13。在仓库根目录执行以下命令，下载原始数据并生成清洗后的 Parquet 文件。数据按标签分层，随机种子为 42，训练、验证和测试集分别有 453,549、56,694 和 56,694 条。[数据来源](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) · [本次划分的评论 ID](data/split_ids.csv.gz)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL --retry 3 https://www.kaggle.com/api/v1/datasets/download/snap/amazon-fine-food-reviews -o amazon-food.zip
unzip -p amazon-food.zip Reviews.csv > data/Reviews.csv
python prepare.py
```

运行五种基线，或只运行指定模型，例如 `python baselines.py svm`。macOS 上运行 LightGBM 需要可用的 OpenMP 运行库。

```bash
python baselines.py
```

训练深度模型前，在同一环境中安装与显卡驱动兼容的 PyTorch（原实验记录为 2.15.0）。BERT 首次运行会获取代码中指定版本的预训练权重。加上 `--smoke` 可用小样本验证训练流程。模型按验证集 Macro-F1 选取最佳轮次。[PyTorch 安装说明](https://pytorch.org/get-started/locally/) · [BERT 模型版本](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)

```bash
python train_deep.py textcnn --device cuda
python train_deep.py bert --device cuda
```

运行级联评估时，脚本会重新拟合 SVM，并按评论 ID 读取已保存的 BERT 预测。使用仓库自带的预测时，完成数据准备即可运行此步。重新运行实验会更新对应的结果文件。

```bash
python cascade.py --dedup
```

原始 CSV 的 SHA-256 为 `a88348c20ed3f85d647e8fbaac0a730ab2f09f95e5d1f4bcf1f9e3650ef624d7`。论文报告清洗后有 567,085 条，本次实现少 148 条。论文未提供原始划分索引，两组指标的差异可能同时受到样本划分与模型配置的影响。
