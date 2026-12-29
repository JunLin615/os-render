# 单机持久队列

几个独立 Agent 可通过同一台机器上的专用目录提交工作，不需要打开端口。客户端可先提交并退出。前台 broker 按需启动渲染进程，任务、状态和成品在 broker 退出后保留。增量建模、逐步 patch 或同一会话内连续拾取可用 [内存作业池](JOBS.md)。持久队列的每个请求必须独立可执行。

## 直接监督请求文件

~~~text
os-render queue run work/queue samples/reference-request.json --agent product --retries 2
~~~

0.3.3 的文件入口接收一份普通请求。Python 可用 `Queue(root).apply_file(path, agent="product", retries=2)`。支持 render、observe、scan、dataset 和 query。首次提交时把几何和纹理存入队列内的不可变场景库。请求中的相对场景路径以请求文件所在目录为基准，场景中的贴图和 NPY 以场景所在目录为基准。内联场景的基准是请求目录。已有的 `store` 与 `scene_id` 句柄直接复用。输入需来自可信来源。

队列接管 `out` 和 `checkpoint_dir`，不覆盖调用方提供的原位置。回复中的 `queue_managed` 列出已接管的字段。程序只在退出码为 0 且 `status=done` 时消费返回的 `out` 与 `publication`。原输入内容相同的客户端可重复执行命令。原输入已变更时会生成新任务，若要继续已提交的旧作业，保留 `job` 后用 `drive`。`--key` 可绑定幂等键。`--workers`、`--memory-mb`、`--gpus`、`--cache-slots`、`--worker-limit-mb` 和 `--share-seconds` 控制接管时的本地资源。`--timeout` 约束等待，请求中的 `timeout` 约束单次执行。`--priority` 为 −10 至 10。

普通命令 `os-render request.json` 以进程工作目录解析相对路径。需要与文件队列复算时，直接调用前将工作目录设为请求所在目录，模型文件与请求放在同一目录，或使用明确的绝对资源路径。下例从不同目录启动直接进程和多个队列客户端，独立核对所有对象编号与深度数组、发布清单、重复提交和任务身份。

~~~text
python -I -B -S examples/check_supervision.py work/check-cpu --device cpu --clients 6 --frames 24
python -I -B -S examples/check_supervision.py work/check-gpu --device cuda --clients 12 --frames 96
~~~

驱动只用标准库。默认使用当前解释器启动已安装的渲染器。使用独立目录安装时将安装回执的 `install.command` 数组编码为一个 JSON 参数传给 `--argv`，其中的文件路径须为绝对路径。输出目录须为新目录。成功退出后读取 `report.json`。等待次数随调度和硬件变化。每次测试有一份独立直算结果和一份队列内的共享结果。

完整离线包的 `START.json` 提供 `supervision` 字段。将其中的 `append_argv` 替换为本机参数后追加到安装回执的 `install.command`。独立进程若从单帧紧凑结果回查，需同时传回 `out` 和 `scene`。前者是目录字符串，后者是不可变场景句柄对象。按 `compact_pick` 的 JSON 模板替换，保留整数像素和对象的类型。只传紧凑帧会收到 `SCENE_REQUIRED`。此模板适用于没有额外姿态或几何更新的单帧。时间线需使用对应帧的几何修订和帧目录。

文件入口默认允许 2 次崩溃重试，普通 `apply` 沿用 1 次。`WORKER_LOST` 表示工作进程退出或回复管道断开，`BROKER_LOST` 表示调度进程中断。历史记录中的 `retry_scheduled=true` 表示已安排重试，调用方继续等待同一作业。为 false 且作业已失败时，先检查显存、环境和输入，再明确调用 `retry` 与 `drive`。`retryable` 只说明可否重试。进程退出码放在 `exitcode`，主动结束未退出的工作进程时 `supervisor_terminated` 为真。

## 跨队列 GPU 协调

不同安装目录、临时目录或队列的 0.3.3 进程以首个可见 CUDA 设备的 UUID 区分同一块卡。Windows 使用当前登录会话的命名互斥量，Linux 使用同一用户和本地 `/tmp` 下的文件锁。无法识别时使用共同的备用锁。GPU 首交、扫描及其统计、Studio 和科学路径进入 GPU 计算前等待，逐帧释放。上一个进程被结束时系统释放锁。等待会计入超时，可由取消标记打断。`frame.json` 的 `gpu_admission` 报告范围、是否等待、等待毫秒数以及 Windows 是否接管废弃互斥量。

锁只协调使用该协议的 OS Render 进程。其他 GPU 软件、旧版、不同登录会话或不同文件系统命名空间没有这项约束。不同进程仍可各自保留显存。多 Agent 应共用同一队列，让同一工作进程复用原生场景、合并请求并限制显存。单次直接调用和 `serve` 进程本身没有外部监督，原生后端崩溃可能使它们直接退出。长序列优先使用 `queue run`。

## 自主运行与接管

客户程序可直接执行 `os-render queue client ROOT`，每行发一个控制请求。也可用 `os-render queue client ROOT CONTROL.json`。同一队列使用同一安装、工作目录语义及资源上限。一次调用完成提交、选举、执行与成品校验的最短请求如下。

~~~jsonl
{"op":"apply","agent":"vision-1","request":{"scene":{"objects":[{"id":"body","box":[3,4,5]}]},"size":[320,240],"outputs":["rgb","object"],"device":"auto","memory_mb":512},"broker":{"workers":2,"memory_mb":2048,"cache_slots":2}}
~~~

- `apply(request, agent=..., broker=..., timeout=...)` 支持 submit 的幂等键、重试、优先级和复用参数。传给 broker 的字段可为 workers、memory_mb、worker_limit_mb、cache_slots、gpu_indices、share_seconds。未给总内存时 apply 取 2048 和请求预算的较大值。回复含 job、duplicate、broker_runs，只有 done 成品可用。协议调用成功并不意味着作业成功。
- `submit_many(requests, agent=..., keys=..., priority=0, retries=1, reuse=True)` 一次提交 1 至 256 个请求，规范化负载合计不超过 16 MiB。整批提交或回滚，jobs 与输入顺序相同。可给等长 keys。返回 accepted 和 duplicates。对多个结果用 `status_many(jobs,verify=False)` 和 `wait_many(jobs,timeout=None,verify=True)`。查询列表 1 至 1024 项，按首次出现顺序去重，返回 jobs、counts、pending。大成品校验在线程中并行重读，校验时不占用 SQLite 写事务。
- `drive(jobs,workers=2,memory_mb=2048,verify=True,timeout=None)` 在等待期间竞争本机独占锁。锁被占用时继续观察。原持有者异常退出后，其余等待者可自动接管。持锁者也会按调度策略处理队列里其他符合预算的工作，不会只执行自己的请求。默认在目标结束或等待到期后停止新派发，等已派发工作收尾再释放锁。因此等待 timeout 可能不是调用的最长墙钟时间。每个请求内的 timeout 才限制工作进程执行。无存活调用方时不运行后台服务，下一次 drive、apply 或 broker 启动时恢复。
- 长时间吞吐优先时使用一个前台常驻 broker，避免重复创建 Python 与 CUDA 上下文。独立客户端用 submit 和 wait。Windows 及 Linux 的 Python 调用请在可导入的脚本中用主模块保护，不能从没有入口文件的临时解释器启动多进程。

## 多调用方批量执行

~~~jsonl
{"op":"apply_many","agent":"assembly-3","requests":[{"scene":{"objects":[{"id":"part","box":[2,3,4]}]},"size":[160,120],"outputs":["object"],"device":"auto","memory_mb":512},{"scene":{"objects":[{"id":"part","box":[2,3,4]}]},"size":[160,120],"outputs":["depth"],"memory_mb":512}],"timeout":240,"broker":{"workers":2,"memory_mb":2048,"share_seconds":10}}
~~~

- `apply_many` 接收 submit_many 的 requests、agent、keys、priority、retries、reuse，另加 broker、timeout。返回 jobs 与请求一一对应，每项有 job、status、attempt、duplicate。accepted 和 duplicates 按输入数计，counts 按唯一 job 计。默认校验全部 done 成品。按 job 调用 status 获取个别路径和细节。若需更大吞吐，多个客户端独立按不超过 256 条的批次提交。
- 队列容量为 1024 个活动任务。`submit` 和 `submit_many` 不能立即接收时返回 CAPACITY。`apply` 和 `apply_many` 遇到满载会自主参加调度，等待整批空位后在一个事务内提交，回复中 backpressure 表示是否遇到过容量不足。不会拆分批次或挤掉其他调用方。若接管后继续执行需要另一构建或更大的内存预算，仍可返回 CAPACITY。满载期间调用方进程退出且尚无完整提交时，重新发送原始请求即可。关心跨调用幂等性时保留相同的 keys。
- `broker.share_seconds` 可使获得调度权的一方在自身任务结束后继续处理同一队列中可执行的请求，剩余积压较多时减少重复 GPU 初始化。drive 直接传 share_seconds。默认 0，范围 0 至 86400 秒。不会额外等待新请求。到期或达到等待 timeout 即停止新派发，已在运行的任务会先收尾。没有调度权的客户端在自身结果就绪后即可返回。
- 以整批吞吐为目标时，可将 share_seconds 设成 30 或 60。单个前台 broker 长期运行则无需这个参数。始终只对同一机器上的同一队列互斥。多个不同队列不会互相协调显存和 CPU 总额。

## 从首帧开始

在装有 OS Render 的 Python 环境运行下列脚本。Windows 使用 spawn，启动 broker 的入口必须有主模块保护。out/agent-queue 应为新目录或本队列上次创建的目录。不要放进源码目录、场景存储目录或其他人的工作目录。

```python
from os_render.durable import Queue

if __name__ == "__main__":
    q = Queue("out/agent-queue")
    request = dict(
        scene={"objects": [{"id": "plate", "box": [8, 6, 2]}]},
        outputs=["rgb"], size=[320, 240], memory_mb=512,
    )
    a = q.submit(request, agent="inspection", key="fixture-v1")
    b = q.submit(request, agent="report")
    assert a["job"] == b["job"]
    q.run(workers=1, memory_mb=1024, drain=True)
    result = q.wait(a["job"], timeout=10)
    assert result["status"] == "done", result
    print(result["out"], result["publication"])
```

如果已有常驻 broker，客户端省略 q.run。启动独立进程的命令如下。

```text
os-render queue broker out/agent-queue --workers 2 --memory-mb 2048
os-render queue client out/agent-queue
```

第一条命令保持前台运行。第二条命令在其他终端或调用进程中读写 JSONL，每行一条控制消息和一条回复。也可让客户端只读一份控制文件，执行 `os-render queue client out/agent-queue submit.json`。一次性消化已有任务可在 broker 命令后添加 `--drain`，队列空时退出。客户端的 EOF 不停止独立 broker。broker 的 Ctrl+C 会中断执行，重启同一目录即可触发恢复。

```jsonl
{"op":"submit","agent":"inspection","key":"fixture-v1","request":{"scene":{"objects":[{"id":"plate","box":[8,6,2]}]},"outputs":["rgb"],"size":[320,240],"memory_mb":512}}
{"op":"stats"}
```

submit 返回 job、当前 status 和 duplicate。将下方 JOB 替换为回复中的 64 位十六进制 job。每条指令独立使用，wait 阻塞当前客户端的读取循环，其他客户端仍可操作。

```jsonl
{"op":"status","job":"JOB"}
{"op":"wait","job":"JOB","timeout":30}
{"op":"history","job":"JOB"}
{"op":"cancel","job":"JOB"}
{"op":"retry","job":"JOB"}
```

| 接口 | 语义 |
| --- | --- |
| submit(request, agent="local", priority=0, retries=1, key=None, reuse=True) | 新建或返回原作业。重复提交不会提升优先级、改变重试次数或自动重启失败作业。 |
| status(job, verify=False) | 读取数据库记录。传 verify=true 时对已发布成品逐文件重新计算 SHA-256。 |
| wait(job, timeout=None, verify=True) | 等待终态，默认校验全部成品。客户端等待超时不会中止作业。 |
| cancel(job, agent=None) | 传 agent 仅撤回对应兴趣，最后一份兴趣撤回才实际取消。相同 agent 的重复提交只算一份。省略 agent 将全局取消。queued 可直接取消，running 转 cancelling，publishing 起已承诺发布。 |
| retry(job) | 仅重排 failed、timeout、cancelled，保留 job 和累计 attempt，不恢复已耗尽的自动重试次数。已有结果目录或构建改变时拒绝。 |
| history(job) | 返回持久化的状态迁移、全局序号、尝试次数、时间和失败详情。 |
| stats() | 各状态总数、活动作业、工作进程 PID、预留内存和 broker 锁状态。进程刚崩溃时，活动记录会保留到下一次启动恢复。 |

Python 中请求错误抛异常。JSONL 返回 status=error 和诊断，可继续发送下一条。failed、timeout、cancelled 是作业终态，和控制请求报错分开处理。生产者应检查最终 status。broker 的 drain 汇总包含该目录的历史记录。

## 输入边界与复用

- request 是普通 Session 请求，操作限 render、observe、scan、dataset、query，省略 op 表示 render。**不要传 out**。每次请求包含 scene，可用内联场景、内联 OS Mech 观察包，或形如 `{"store":"D:/render-scenes","scene_id":"<64位小写十六进制 SHA-256>"}` 的已验证存储句柄。存储路径须为绝对路径，存储和队列各用独立目录。内联 JSON 按规范化 ASCII 编码最多 16 MiB。
- 队列拒绝场景文件路径、mesh_npy、texture、cancel 文件和回调。检查包含嵌套补丁。外部文件应先交给支持它们的不可变存储，或将数据内联。不得在访问期间改写存储文件。单次 timeline 可改变对象和视图，不能切换场景、设备或内存与超时预算，也不能与 views 嵌套。views、timeline 最多各 512 项。
- 默认按排序后的 JSON 与构建指纹合并任务。请求补齐 op、memory_mb、timeout 并规范化 gpu 别名。数组顺序有意义。指纹覆盖本包的 Python 模块字节、Python、操作系统类别和主要依赖版本，不覆盖设备驱动、硬件或运行时负载。device=auto 返回首次完成时的实际后端结果。更换硬件后要求重算时使用 reuse=false 和新 key，或使用新目录。请勿在 broker 运行期间替换代码。
- key 为队列全局幂等键。绑定后即使 reuse=false 也返回原任务，同键不同请求或构建会报错。未指定 key 且 reuse=false 时每次创建独立任务。默认共享时同一输入由最先提交者确定 agent、priority、retries。向共享任务登记不同 agent，取消时携带自身 agent 仅撤回这份兴趣。完全独立执行用 reuse=false 和新 key。
- 提交时验证基本契约、引用、分辨率、通道和预算，几何、材质和具体后端兼容性在隔离工作进程验证。队列接收任务不表示场景一定能成功渲染。

## 调度与成本

每目录同时一个 broker，Windows 通过 msvcrt 的字节锁，POSIX 通过 flock。锁随持有进程退出释放，不能靠手工删除锁文件切换主进程。SQLite 采用 WAL 和 FULL 同步，幂等键与任务记录在同一写事务提交。大请求单独存储，状态切换无需重复写入原始场景。

最多 1024 个活动任务。每次调度优先选择最近最少获服务的 agent，同一 agent 内优先级范围 -10 至 10，每等待 5 秒增加一个等效优先级，同级按提交顺序。已运行任务不抢占。暂时放不下的任务可被小任务绕过，等待 5 秒后会保留空闲预算，直到其他任务释放资源。agent 为协作标识，不提供身份认证。

默认两个 CPU 槽和一个按需创建的 GPU 槽。query 只使用 CPU，auto 路由到 CPU。其余作业中，device 为 cuda、gpu 或 auto 时占用 GPU 槽，包括实际后端回退 CPU 的情况。声明的 request.memory_mb 默认 1024，活动任务预留总量不得超过 broker 的 memory_mb。单项超上限时作业失败，调整 broker 上限后可手动 retry。声明预算不等于实际 RSS，也不包含显存、数据库、宿主进程或全部闲置缓存。需要工作进程限制时用 `--worker-limit-mb N`，由底层 Pool 执行，适用平台与行为见 [作业池说明](JOBS.md)。request.timeout 默认 120 秒，最大 86400 秒，约束一次工作进程执行，排队和校验发布耗时另计。

## 发布、恢复与限制

1. broker 在 SQLite 中递增 attempt 并生成全新随机令牌。工作进程只向 staging/令牌 写入。多帧与 Studio 请求另用稳定的 checkpoints/job 目录，跨尝试保存进度。
2. 帧首次写入即使用最终目录。后台线程完成报告路径转换，写入规范化 request.json，计算文件哈希并写 publication.json。发现未完成标志、链接或缺失基本成品时不会发布。
3. broker 在事务中重新检查取消状态，提交 publishing、回复和清单摘要，再在同一文件系统内将整个目录重命名为 results/job，最后提交 done。客户端只消费 done，其 out 为最终绝对目录，result 继承 Session 回复，request_file 和 publication 分别指向复算请求与完整性清单。
4. 如果进程中断发生在 publishing，重启将核验暂存或最终目录并继续发布，不再调用渲染器。更早中断的 running 和工作进程崩溃默认允许一次额外尝试，retries 可设 0 到 10。超时、确定性错误和取消不自动重试。重复计算可能发生，但同一 job 仅发布一次。完成后重复提交和默认 wait 均会重新校验输出，损坏时抛错，不会覆盖已有目录。
5. 使用受信任的本机专用空目录，勿使用网络盘、同步文件夹、链接目录或多个文件系统挂载点。不要移动队列，元数据中保留绝对路径。此设计用于进程故障恢复，未提供断电情况下跨文件系统的事务保证、远程访问、恶意客户端隔离或自动垃圾回收。中断的暂存文件和检查点可能占用磁盘。发布目录只读消费，compare 在未另给 out 时跳过写图。保留场景存储才能复算使用句柄的作业。

## 检查点、发布与磁盘

- 对 timeline、views 及 dataset 自动记录逐帧收据。重试时从头重放场景变更，核对帧参数、几何及文件哈希，再把通过验证的旧帧移入本次独占目录，重新计算损坏或缺失帧。dataset 再生成标签与标定。查看每帧 frame_checkpoint，使用 `resume_frames=false` 可关闭逐帧恢复。Studio 色彩图还可复用 [采样检查点](STUDIO.md)。
- 发布由两个后台线程并行封存，等待队列有界。数据库提交、取消确认及最终目录改名由单一 broker 负责。工作进程交回结果后即释放调度预留，stats.running 是占用的工作槽，stats.sealing 是仍在校验或发布的任务。期间 job 的状态仍可能为 running，先检查终态。history.runs 记录尝试号、领取和正常交回时间、worker、gpu_index、cache_hit 及执行秒数。硬中断的尝试可能没有结束字段。
- `queue broker ROOT --workers 4 --memory-mb 4096 --cache-slots 2 --gpus 0` 为指定 GPU 保留一个独立进程。多卡可给逗号分隔的可见编号。资源限制、设备隔离和缓存复用见 [JOBS.md](JOBS.md)。
- 空闲时用 `{"op":"reclaim","jobs":["JOB"],"dry_run":true}` 检查可回收文件数与字节数。替换 JOB 为实际 job。仅在明确给 dry_run=false 时清除指定任务的私有检查点和有运行记录的旧尝试目录。先锁定队列并校验所有指定任务已 done、成品清单与文件一致、路径没有链接。仍运行的 broker、失败任务或损坏成品会拒绝操作。中断后可以重试。不会清除成品、场景库、数据库、未知临时目录和历史事件。

## 早期队列基线复测

本版跨进程压力和故障注入见 [ACCEPTANCE-0.3.md](ACCEPTANCE-0.3.md)。

```text
python -m unittest discover -s tests -p test_durable.py -v
python -m examples.durable_stress
```

Windows x64、Python 3.12.6、221b9a6 基线加本实现，8 项测试通过，单次 7.580 秒。覆盖 3 个独立客户进程重复提交、杀死渲染工作进程、运行中取消、锁互斥、输出损坏、路径冲突、内存预算与调度顺序。故障测试让真实 broker 进程分别在领取任务后、提交 publishing 后和目录重命名后立即退出，验证重启后的执行次数分别为 2、1、1，三种情况都只记录一次 done。另验证 observe、dataset、query 和 timeline 报告中无暂存目录引用。

负载样例使用两个独立生产者进程，一个 CPU 渲染进程，128×96 RGB。单次冷启动 192 次提交中 176 次合并，执行 16 次并发布 16 个目录。提交阶段 0.9969 秒，全流程 2.5525 秒，包含客户端启动、校验与回收。该样例不测试 GPU、Linux、内存硬上限或 Studio 断点续算。
