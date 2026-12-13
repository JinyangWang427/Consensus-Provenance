# 复现固定票数的基准总分实验

从仓库根目录运行。只核验已保存的数字需要标准库。完整重算需要 Python 3.12、CPU、数 GB 本地空间，以及首次获取公开文件时的网络。所有程序都可以脱离其他工作区项目运行。保留 Python 的断言检查，避免使用优化模式。

~~~bash
python3 -B maj/verify.py
python3 -B theory/odd_flip.py
python3 -B maj/check_small.py
~~~

第一条检查结果之间的关系。后两条分别检验早期人类投票理论和本次早停估计的小规模枚举。仅运行这三条无法重新验证公开数据。

[新一轮复核](transfer_results.md)使用额外上游源码与 PRICE 训练池，分开运行 `python3 -B -m maj.verify_transfer` 和 `bash maj/replay_transfer.sh data/transfer-rebuilt data/maj`。原 `maj/replay.sh` 覆盖原有项目文件，两组程序可单独重跑。

## 从公开文件重建输入

~~~bash
python3 -m venv .venv-maj
source .venv-maj/bin/activate
python3 -m pip install -r maj/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B maj/data.py
python3 -B maj/asc_data.py
python3 -B maj/gsm_data.py
python3 -B maj/gsm_new.py
python3 -B maj/gsm_repeat.py
python3 -B maj/mt_data.py
~~~

原始文件和派生数组在被 Git 忽略的 data/maj 下。每个适配器都检查固定版本和摘要。三个 GSM 文件依次依赖前一个步骤的输出。重复实验按顺序拼接前 726 和后 483 题，取不同的生成位置。下载来源及派生字段记录在该目录的 provenance 文件中。数据许可由各发布方指定，仓库只存脚本、哈希与统计结果。

| 输入 | 具体做法 |
|---|---|
| [PRICE](https://huggingface.co/datasets/zach-wang/PRICE-rollouts/tree/361fd8185d9f4391cc0f775477bee13ae635e5e4) | 使用 Qwen2.5-1.5B 和 Llama-3.2-3B 的 MATH-500 池，每题 128 个槽位。四个 32 票块共用问题。|
| [困难 MATH](https://huggingface.co/datasets/ChrisMcCormick/math-rollouts/tree/52a6d84f695f0f6820ee4c6d26d0f0b1d00b79a6) | Qwen2.5-Math-1.5B。取测试题并排除 MATH-500 的重复题，保留 2,275 题，每题 64 个槽位。|
| [Adaptive-Consistency](https://github.com/Pranjal2041/AdaptiveConsistency/tree/899ab565ebc561c8c16a2217b98224031f1ff1c0) | 从作者压缩档案取宽度为 40 的行。用上游单条评分程序处理 1,996,400 个槽位。每个槽位计一次调用。|
| [GSM8K-Platinum 采样](https://huggingface.co/datasets/mnoukhov/gsm8k-platinum-qwen2.5-0.5b-base-1024samples/tree/3a2e3cf96cd48d6c2586854cfd920f242e390f8b) | Qwen2.5-0.5B Base。核对 [官方题目和答案](https://huggingface.co/datasets/madrylab/gsm8k-platinum/tree/e762492455a1cf7967de89f05b6bef72fc713b66) 的联合摘要。按发布顺序取每题前 128 个槽位，不使用发布者的 pass_count。用固定分词器重算生成文本长度。|
| [OLMo MT control](https://huggingface.co/datasets/reasoning-cues/rollouts-mt-control/tree/86b2504ced414e9c4aa4672a270abe8a52feded5)、[chicken-all](https://huggingface.co/datasets/reasoning-cues/rollouts-mt-chicken-all/tree/f3775b28710a2707e1d463db85835b65b09dd876)、[question-okay](https://huggingface.co/datasets/reasoning-cues/rollouts-mt-question-okay/tree/02613a6fe62e5ed0039588b9cb61e1ccbb6a4d73) | reasoning-cues 以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。使用 42 份 none 条件摘要，题内将相同答案字符串编码为同一类，空答案禁投并置零。模型卡中的两处长度上限与所选摘要不同。成本按实际记录的 tokens 累加。|

GSM 数字提取优先读取完整的数字框，再取四个井号标记后的数，灵活解析可以回退到末尾数字。该实现参考了 [lm-evaluation-harness 的 GSM8K 任务](https://github.com/EleutherAI/lm-evaluation-harness/blob/b733598568fde3afa0e008892f8e7bb18cd472b6/lm_eval/tasks/gsm8k/gsm8k.yaml)。严格解析把无明确标记的答案当作无效，仍计费。两套解析会改变被估计的满票分数。

## 重跑全部成本、误差与区间

~~~bash
bash maj/replay.sh data/maj-rebuilt
python3 -B maj/verify.py --results data/maj-rebuilt
~~~

脚本要求指定独立输出目录。它复制 [冻结的校准权重](../results/maj/frozen.json)，重新估计其他各项，并与存档 JSON 逐项比对。浮点数允许相对误差 1e-6、绝对误差 1e-8。两张图分别由 [figure.py](figure.py) 和 [transfer_figure.py](transfer_figure.py) 生成，字体与渲染库可能影响 PDF 字节。另可独立重算校准器和检查其数值证书。

~~~bash
python3 -B maj/mixture.py --target-size 483 --out data/maj-refit.json
python3 -B maj/check_mixture.py --results results/maj --data data/maj
~~~

[上游核对](check_upstream.py) 下载并在 SHA-256 匹配后执行上述 Adaptive-Consistency 和 [F2R](https://github.com/Bar-A-94/F2R/tree/74c9bfb8a5b9126e6c28f1879cd1cf8bade5d9cc) 的固定源码。共检查 2,640 个票对、4,608 条真实流和 96 条构造流。核对项包括停止决策、花费及提前返回的答案。完整票统一采用并列类平均。原项目的最终选答逻辑与本评测的计分方式有区别。

若所有文件已经由上述命令下载到默认目录，可在各数据命令后加 --offline，再运行下方命令。已有相同结构的备用缓存时，data.py、asc_data.py、mt_data.py 和 replay.sh 的第三个及以后参数支持 --cache 路径。备用缓存仅用于读取已校验的输入。

~~~bash
bash maj/replay.sh data/maj-offline data/maj --offline
~~~

新增的 [开源基线核对](open_baselines.md) 随上述重算一起执行。首先对 76 个原始文件逐题调用 ASC 作者的评测脚本，然后在 32 票档案上测试共用的在线接口，最后用 Numba 加速的独立模拟检查判分规则。第一步额外读取作者发布的 outputs.zip。离线重算需在默认缓存或指定的备用缓存中保留压缩档。

## 评测接口

~~~bash
python3 -B -m maj.example
~~~

默认用 Qwen 的 500 题做一次随机回放。种子 20261 的估计为 66.294%，95% 区间约为 [65.053%, 68.008%]，读取 6,966 条，消耗 4,631,929 个记录中的生成 token。完整档案是 16,000 条、8,926,895 个生成 token。一次回放的偏差不能代替对所有重排求得的 RMSE。

在线接入时，每题提供一个无参数回调 read，每次调用才产生下一个三元组。第一项为题内一致的非负整数答案类或无效值 −1，第二项为二值评分，第三项为本次生成消耗的非负整数。无效答案评分为零。每题预先独立均匀打乱 32 个槽位的种子，调用顺序不能改变给定槽位的结果。切勿按长度或正确性挑选槽位。

~~~python
from maj.example import audit
from maj.screen import run

def evaluate_with_interval(readers):
    return audit(readers)

def evaluate_with_grade_screen(fresh_readers):
    rows = [run(read) for read in fresh_readers]
    return dict(score_pct=100*sum(row[0] for row in rows)/len(rows),
                calls=sum(row[1] for row in rows),
                completion_tokens=sum(row[2] for row in rows))
~~~

两个函数需要各自从头开始的流。第一个使用 [三张票计分与区间](mean_interval.md)。第二个使用 [16 票判分规则](screen.md)，其点估计可以超出通常评分范围，不能套用第一个函数的区间。上线前还需单独验证随机种子是否可重放、批处理顺序是否影响生成，并测量首段编码、判分和等待时间。这里没有执行在线推理。
