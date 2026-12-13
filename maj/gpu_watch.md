# 单卡等待与在线试跑

在项目根目录执行。需要已准备的 data/dpo/model 权重和 data/maj/raw/gsm 下的第一个 GSM8K-Platinum 分片。脚本复用 [本仓库的权重校验](../downstream/download.py)、[答案解析器](gsm_data.py) 和 [在线早停接口](screen.py)，使用本地 PyTorch 与 Transformers。监控只调用 nvidia-smi，适用于该工具能读取单卡及进程列表的主机。

~~~bash
python3 -B -m maj.gpu_watch --once
python3 -B -m maj.check_gpu_watch
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python3 -B -m maj.live_pilot --check
~~~

下方命令用于首次启动。已有同名会话时无需重复。状态在 data/maj-gpu/status.json 中，最近的采样保存在 samples.jsonl 和 previous.jsonl 中。当前主机重启或 tmux 服务终止后，后台任务也会停止。

~~~bash
umask 077
mkdir -p data/maj-gpu
tmux new-session -d -s consensus-maj-watch -c "$PWD" 'umask 077; exec python3 -B -u -m maj.gpu_watch >>data/maj-gpu/watcher.log 2>&1'
touch data/maj-gpu/armed
~~~

默认每 30 秒采样，连续至少 120 秒利用率不超过 5%、已用显存不超过 2,048 MiB、可用显存至少 8,192 MiB 且无计算进程，才允许启动。查询异常、长间隔、设备改变或繁忙均会重置空闲计时。和同机已有实验使用同一把文件锁。锁只对遵循该约定的作业生效。启动前再次核对占用。运行期间约每 5 秒检查一次，检测到多个计算进程时只停止本次启动的子进程，继续排队。单次运行限时 20 分钟。

一次试跑用 Qwen2.5-0.5B-Instruct 在前两道题上分别实际执行完整 32 次生成和提前终止，次序交叉。每次生成最多 128 个 token。相同的槽位使用相同的随机种子，比较生成 token ID 的摘要。两条路径的共同前缀如有差异，不能视作相同的固定面板。结果保存到 pilot.json，进度写入 pilot.log。测试只验证串行链路和计时，不代表批量服务的加速效果。成功后保留监控并停止重复试跑，失败时检查 failure.json 与日志。

如需停止监控和本次试跑，在根目录执行下方命令。重启前确认旧会话已结束，移走 STOP 标记。保留既有结果，避免重复调度。

~~~bash
touch data/maj-gpu/STOP
~~~

## 配对开源基线试跑

新增的 [配对测试](baseline_live.py) 使用同一个监控程序和同一把锁，由 --baseline 参数选择。此模式仍然写入 data/maj-gpu/status.json，字段 experiment 为 maj.baseline_live。监控目录中的 STOP 同时适用于两种模式。旧的 data/maj-gpu/pilot.json 保留原样，新结果写入 data/maj-gpu/baseline/pilot.json。若任务被抢占，已完成的各题各方法记录可以复用，尚未完成的单个方法重新开始。逐题的生成 Token ID 仅存放在被忽略的目录里。重叠前缀不一致时不得将结果解释为同一面板的配对实验。

只有在旧监控未运行且未请求停止时才需启动新会话。先按 [工程排查记录](open_baselines.md) 获取固定版本的基线文件并通过离线预检。

~~~bash
umask 077
mkdir -p data/maj-gpu/baseline
tmux new-session -d -s consensus-maj-watch -c "$PWD" 'umask 077; exec python3 -B -u -m maj.gpu_watch --baseline >>data/maj-gpu/watcher.log 2>&1'
touch data/maj-gpu/baseline/armed
~~~

## 64 题完整批量生成

按[事先记录的设置](batch_protocol.md)选择题目。新队列和早期试跑分别写入独立目录，沿用同一设备文件锁。每批四道题，每题同时生成 32 条。用同一批完整生成做随机顺序回放。该设置已经支付所有候选的费用，实测的只有完整生成用时。结果包括批内填充位置、每题内重复序列数、结束符检查以及三个评分协议。修复转义美元符号的解析器仅用于新报告。历史生成可按旧口径复现。

~~~bash
umask 077
mkdir -p data/maj-gpu/batch
python3 -B -m maj.check_gpu_watch
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python3 -B -m maj.batch_live --check
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python3 -B -m maj.check_batch_report
touch data/maj-gpu/batch/armed
python3 -B -u -m maj.batch_live --queue
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python3 -B -m maj.batch_report
~~~

日志在 data/maj-gpu/batch 下。用 --wait 可以在另一个会话提前启动报告脚本，pilot.json 到齐后自动检查并写 report.json。--partial 只用于调试，会将未完成状态标为 true。移除该目录下的 armed 可撤销排队。data/maj-gpu/STOP 可停止整个项目的设备任务。重启时检查现有日志，已完成批次只有在模型版本、生成配置、题号、输入哈希、设备和软件版本一致时才能复用。

共享卡繁忙时可另做 CPU 对照。它使用相同问题、每批种子和生成协议。设备间随机数流与数值路径不同，不能进行逐 token 的配对耗时比较。两种结果不能合并为 128 个独立问题。CPU 的停止标记是 data/maj-gpu/batch_cpu/STOP，在批次边界生效。

~~~bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python3 -B -u -m maj.batch_live --cpu
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python3 -B -m maj.batch_report --folder data/maj-gpu/batch_cpu
~~~
