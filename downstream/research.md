# 用多票偏好筛选训练 DPO 的实验依据

**要检验的命题**是在同一起点、同等优化预算下，按五位真人的票差筛选摘要对，能否让策略在未训练的帖子上更常选中留出评分员偏好的摘要。论文中的 40% 源自可识别性与覆盖率的约束。它没有优化 DPO 的训练损失。只有这项实验证明有增量后，才有理由为训练收益投入更大的模型和生成评测。

本页区分已核验的数据规模与建议实验。实际完成的模型、训练方式、种子、样本量与结果以运行记录为准。以下文献链接均指向原论文、作者仓库或官方数据卡。

**本轮先导实验的选择**详见[实验方案](protocol.md)。用 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 在官方 train 子集训练。主评测固定用整个多票 validation，另分别看 valid1、valid2，全程不利用这两部分调参。主比较为 Symmetric 减等量 Random，主指标为隐式奖励排序与预留人票的支持率。首轮只更新末层 MLP 的一个低秩适配器，可以缓存全部冻结的前向激活。这个设定首先检验数据选择对局部更新的影响，不能外推到全层训练。另完成两项等量票差匹配对照，并在全部 24 层的 Q/V 投影上复验三个核心组。没有用验证集调参，也未评估自由生成。

## 数据选择与可用规模

首选 [OpenAI 摘要比较数据](https://huggingface.co/datasets/openai/summarize_from_feedback) 的 Reddit 部分。[原始论文](https://proceedings.neurips.cc/paper/2020/file/1f89885d556929e98d3ef9b86448f951-Paper.pdf)使用真人比较优化摘要质量，[原始 DPO 论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract.html)也研究了摘要生成。这里每条偏好都有原文、两个现成摘要和评分员标识，适合把训练所用的人和评测所用的人全局分开。固定评委 Qwen、Skywork 的双顺序得分已覆盖仓库里的 1,918 个多票比较，无需为不同训练组重新调用评委。

[OpenAI 原始切分说明](https://github.com/openai/summarize-from-feedback#human-feedback-data)将 valid1 用于选模型，将 valid2 留给最终评价。[固定输入](../study/inputs.json)的 Hugging Face validation 文件同时含这两部分。按顶层 split 与原始帖子的哈希复核，得到下表。多票要求为至少五位来源评分员、至少一位留出评分员，计数在这次训练的长度和去重过滤之前。

| 原始子集 | Reddit 原始比较记录 | 多票比较对 | 多票帖子 | 建议用途 |
|---|---:|---:|---:|---|
| train | 92,858 | 1,083 | 255 | 拟合和各组筛选 |
| valid1 | 33,083 | 465 | 91 | 在冻结设置下评测 |
| valid2 | 50,719 | 370 | 104 | 固定方案后评测 |

同一对的不同评分员各占原始文件一行。1,083 对只有 255 篇来源帖子，且它们属于反复评分的特殊子集，不能代表所有训练记录。若合并 valid1 与 valid2，须报告此探索集有 835 对、195 篇帖子。事先看过归档评测，后续复用这些评分不构成一次新的独立确认。训练过程中只读来源票。须将同一帖子的全部候选放在同一侧，检查规范化后的帖子与摘要重复、近重复以及长度截断导致的两答案相同。每个种子共享同一个五人面板，投票方向由候选文本规范排序统一确定。

### 额外评测池和实际取样

训练需要五票，**测试只需要至少一张留出真人票**。按 [归档准备逻辑](../study/prepare.py) 聚合 valid2 的候选，剔除相同答案和同一人自相矛盾的投票，并沿用全局评分员划分。下面是本地对指定版本数据的可用性普查，未对这些候选作模型效果判断。应用训练文本去重、长度筛选后须重数。

| 候选测试池 | 独立帖子或文章 | 比较对 | 留出人票 | 留出评分员 |
|---|---:|---:|---:|---:|
| Reddit，排除 450 个既有多票帖子 | 2,754 | 17,517 | 18,561 | 24 |
| Reddit，进一步排除历史所有来源组共 793 个帖子 | 2,631 | 16,540 | 16,678 | 23 |
| CNN/DailyMail，原始 valid2 中的新闻比较 | 288 | 991 | 1,053 | 8 |

最终从第二行中去除 1 篇规范化后重复的帖子，得到 2,630 篇新帖。新闻排除 8 篇历史文章后得到 280 篇。每篇保留 1 对，合计 2,910 对，[计数清单](../results/dpo_extra_manifest.json)中记录了详细的排除规则。外测和主验证来自同一标注档案，两个测试集按提示隔离，评分员群体有重叠。

两行 Reddit 嵌套，不能合并。第二行对历史分析隔离更强。若推理预算有限，先固定每篇一对，按不含票值的哈希选取，所有方法使用相同的比较对。候选规模以以下步骤计算。

1. 读 reddit-validation.parquet 顶层 split 为 valid2 的记录。对 Reddit，将 subreddit、title、post 三元组按归档规则序列化。对新闻，使用 article。调用 [pair_record](../study/prepare.py) 合并顺序反转和重复评分。
2. 第一行排除 independent-source.jsonl 中 dataset 为 Reddit、mode 为 reserved 且 source[0] 至少为五的全部 group。第二行改为排除 source.jsonl 中 dataset 为 Reddit 的全部 group。新闻行直接取 CNN-DM 记录。
3. 保留票值有效且满足 split_hash('reserved-worker:'+worker) % 3 == 0 的人。过滤没有留出票的比较对。每对先均匀平均人票，再按帖子平均。以上计数仅用有效票的存在性与身份，不按哪边获胜筛选。

这些预留人来自同一归档，跨帖子仍可能重复。若主实验继续调参，建议先封存独立池的 ID 清单和评测代码，再生成对该池的预测。新帖子泛化与新招募人群的泛化仍需分别表述。

### 第二个训练数据源

- [HelpSteer2-Preference 的论文](https://openreview.net/pdf/568b7f47f35992f3d8bf0d2b7e1268d09ecf1d5a.pdf)研究了相近三票聚合和过滤对奖励模型的影响。按[官方偏好数据](https://huggingface.co/datasets/nvidia/HelpSteer2)的 all_preferences_unprocessed 恰有五条记录来数，固定版本 train 有 1,558 对，val 有 89 对。每票给有方向的强度，转成二元票会丢失强度。公开原始条目只有强度和理由，无法据此按评分员全局隔离。该数据适合验证跨任务训练趋势，若要使用官方聚合标签作基线，需同时报告它与五票多数方向不同的比例。
- [MultiPref](https://huggingface.co/datasets/allenai/multipref)每对包含两位普通评分员与两位专家的标注，适合按人群分开测试通用对话的偏好排序。它不能直接充当独立五人面板。其配套工作 [HyPER，ACL 2025](https://aclanthology.org/2025.acl-long.355/)在人工与模型标注之间路由。当前实验的模型只影响是否保留，人类多数方向始终固定。
- [Community Alignment](https://huggingface.co/datasets/facebook/community-alignment-dataset)提供多人对四个回复的选择。只留下选中两个焦点回复的评分员会改变人群。可作为条件式迁移分析，不能把这类选择当成原生二选一票。

## 方法比较

| 训练组 | 用哪些比较对 | 它隔离的因素 |
|---|---|---|
| 起始模型 | 无偏好更新 | 训练前对同一对答案的排序能力 |
| Full DPO | 全部五人多数标签 | 筛选相对直接使用全量的净效应 |
| Random DPO | 从全量中随机取与对照相同数量的比较 | 单纯减少训练数据的效果 |
| Wide DPO | 只保留 5∶0、4∶1 | 删除所有接近打平的票是否更好 |
| Symmetric DPO | 保留全部宽胜，随机保留 40% 的 3∶2 | 理论给出的发布规则的训练效果 |
| Guided DPO | 宽胜全留。3∶2 与固定评委一致时接受 80%，相反时接受 0%，平票时接受 40% | 文本评委能否选出更有用的接近打平样本 |
| Matched DPO | 宽胜全留，随机取与每个 Guided 组相同数量的 3∶2 | 只改变进入训练的具体 3∶2，控制票差构成与数量 |
| VoteSoft DPO | 全量，每对按五人实际票比分配软目标 | 保留少数意见是否优于删除或硬标签训练 |

**最关键的比较**为 Symmetric 对等量 Random，以及 Guided 对各自等量 Matched。固定保留的宽胜和近胜数量后，普通按票差排序并对边界随机打破平局，与 Symmetric 的条件抽样分布相同，不能据此宣传超越同覆盖率票差阈值。只比较 Guided 与 Symmetric 会混入保留数量变化。若要证明 40% 对训练特别合适，应将 0%、20%、40%、60%、80%、100% 在开发集预先比较，并仅在锁定后测试。全量组与子集组同时报告唯一比较数、训练总步数、有效回答 token、不同帖子的数量及重复采样次数。固定步数检验同计算预算，固定遍数检验按数据量自然训练，两者须分开。

### 一个低成本的强对照

令 \(z\) 为多数答案相对少数答案的 DPO logit，含正系数 \(\beta\) 及参考策略校正，\(q\) 为五人中赞同多数答案的比例。对五张票分别做 DPO 再平均，恰好得到

\[
  \mathcal L(q,z)=q\,\mathrm{softplus}(-z)+(1-q)\,\mathrm{softplus}(z),\qquad
  \frac{\partial\mathcal L}{\partial z}=\sigma(z)-q.
\]

初始策略与参考策略相同，故 \(z=0\)。相对硬标签梯度，5∶0、4∶1、3∶2 的倍率依次为 \(1,0.6,0.2\)。Symmetric 对未归一化硬标签梯度的期望保留倍率为 \(1,1,0.4\)。这两个目标从第一步起就会不同。该等式解释了为什么人票支持率升高不能保证训练更好，也说明发布规则中的总体估计系数不能直接当单条训练置信度。

### 相关工作如何约束结论

- [Diverging Preferences，ICML 2025](https://proceedings.mlr.press/v267/zhang25bx.html)发现偏好分歧常伴随任务描述不充分及风格差异，宜单独报告窄胜题的表现和样本覆盖，避免将所有分歧视为标注错误。
- [保守 DPO 的官方实现](https://github.com/eric-mitchell/direct-preference-optimization)使用统一标签平滑。[rDPO，ICML 2024](https://proceedings.mlr.press/v235/ray-chowdhury24a.html)为随机翻转噪声推导损失校正，依赖翻转率及相关模型假设。真人异质偏好没有直接给出随机错标率。把少数票比例代入其噪声参数缺乏依据。若加入 rDPO，先固定候选翻转率并用开发集选择。
- [Geometric-Averaged Preference Optimization，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/688c7a82e31653e7c256c6c29fd3b438-Paper-Conference.pdf)已研究软偏好，包括 Reddit TL;DR，使用模型模拟软标签和几何平均目标。这里的 VoteSoft 直接用真人票做交叉熵。两者损失不同。
- [γ-PO，Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.282/)用模型奖励差调节逐样本训练间隔。[Finding the Sweet Spot，ACL 2025](https://aclanthology.org/2025.acl-long.615/)研究从重复采样的在策略回复中构造偏好对。当前比较对已固定，核心操纵量是从五人投票标签中保留哪些样本。
- [What Matters in Data for DPO?，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3f37b8fbd43303106dd141a602838ad5-Abstract-Conference.html)强调获选回答本身的质量。若筛选显示增益，应增加仅对获选回答做 SFT 的对照，并检查长度差、评委打分和回答来源分布。[MixDPO 预印本](https://arxiv.org/abs/2602.00954)探讨用 SFT 处理困难对，提示低间隔样本可能仍有训练价值。奖励差和五人票差属于不同观察量。

## Benchmark 与判断标准

1. **固定答案的策略排序**。比较策略对 B、A 的条件对数似然之差，只累加回答 token，并报告长度归一化后的敏感性。选 B 的概率记为 \(c\in\{0,0.5,1\}\)，留出评分员选 B 的比例为 \(p\)，这对答案的人票支持率为 \(cp+(1-c)(1-p)\)。另报相对严格留出多数的准确率，后者移除人票平局并注明分母。按帖子等权汇总。
2. **隐式奖励排序**。对每个答案取 \(\beta(\log\pi_\theta-\log\pi_{\mathrm{ref}})\)，再比较两边。它测量相对起始模型的偏好更新，起始模型与自身比较时所有平局都应记半分。[RewardBench 官方实现](https://github.com/allenai/reward-bench)支持这种 DPO 评测，可用于通用奖励排序迁移。摘要训练后的通用奖励表现不宜作为论文主指标。
3. **自由生成质量**。锁定策略和解码预算，在未用过的帖子上真正生成摘要。独立的评委须与筛选评委分开，并做 A/B 位置互换，报告平局、长度、重复和事实错误。可追加 [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail) 测试集的参考摘要重叠指标。已有 [SummEval](https://aclanthology.org/2021.tacl-1.24/) 和 [FRANK](https://aclanthology.org/2021.naacl-main.383/) 的真人分数绑定原有摘要，可测候选排序或事实性诊断。新模型写出的摘要没有这些现成的人类评分。
4. **统计与停止判据**。所有组共用测试样本，按帖子做配对 bootstrap，另报每个训练种子与方法间预测翻转比例。少数几张共享评分员投出的票不能视为独立人群复现。若强对照持平、区间宽或只有隐式奖励改善，结论限于探索性排序结果。若改进集中在更短的摘要、特定训练种子或同族筛选模型，优先检验这些混杂因素。要主张生成摘要更受真人欢迎，需要对实际生成物做独立真人比较。
