# 本地多进程作业池

运行 `os-render pool`，按行写入 JSON。每行恰好一个回复。submit 立即返回 accepted 和 job，省略 job 时生成 UUID。不要把 accepted 当成出图成功。以下示例按顺序输入即可，使用不同输出目录避免未完成作业相互覆盖。

```jsonl
{"op":"submit","job":"a","session":"fixture","priority":5,"request":{"scene":{"objects":[{"id":"plate","box":[10,6,1]}]},"size":[128,96],"out":"out/jobs/a"}}
{"op":"submit","job":"b","session":"fixture","request":{"patch":{"plate":{"translate":[1,0,0]}},"size":[128,96],"out":"out/jobs/b"}}
{"op":"stats"}
{"op":"status","job":"a"}
{"op":"wait","job":"b","timeout":30}
{"op":"submit","job":"free","session":"fixture","request":{"op":"release"}}
{"op":"wait","job":"free"}
```

- status 返回 queued、running 或终态 done、cancelled、timeout、failed、crashed。done 的 result 是原 Session 回复。运行后附调度序号 sequence、工作槽 worker、pid、排队 queued_seconds 和结束后的执行 seconds。wait 阻塞当前控制流，超时返回错误，原任务仍在执行。需要继续取消时用 status 轮询，发送 `{"op":"cancel","job":"b"}`。EOF 排空任务并关闭，Ctrl+C 退出时取消活动任务。默认保留按完成顺序排列的最近 128 个终态，旧记录会被淘汰。任务结果被接收后可发 `{"op":"forget","job":"a"}` 提前释放记录。需要跨进程持久化和崩溃接手用 [队列](DURABLE.md)。
- 默认两个 CPU 槽、一个独立 GPU 槽，均按需启动且进程复用。request.device 为 cuda、gpu 或 auto 时走 GPU 槽，实际支持情况由后端决定。串行化范围限本池。匿名作业默认新建 Session。只读场景句柄可命中进程内 LRU。命名 session 则保留场景与缓存，按提交顺序执行。GPU 会话首次加载即需指定 device，已有 CPU 会话不能迁移到 GPU。显式 release 释放缓存。不同会话及无状态作业按 priority 降序，同级先进先出，已运行任务不抢占。预算或槽不足时允许其他可运行任务先执行。
- 默认 64 个活动作业、8 个命名会话。环境变量 OS_RENDER_WORKERS 和 OS_RENDER_MEMORY_MB 设置 CPU 槽数与运行预算，默认 2 与 2048。每个任务预留 request.memory_mb，默认取 1024 与池预算较小值。预算约束并发声明总量，未包含解释器、队列、闲置缓存或显存，该声明不硬限 RSS。使用路径引用大型场景并显式释放闲置会话。submit 的 timeout 为执行秒数，默认使用 request.timeout 或 120，含子进程冷启动，不含排队，监控约每 10 ms 轮询。
- 排队取消不会影响其他任务。运行中取消或硬超时会终止对应进程，崩溃也会回收该槽，下次调度自动新建进程。该槽所有命名缓存丢失，关联排队任务失败并报告 SessionLost。检查 stats.sessions 后重新加载原场景。未自动重放写入，失败时可能留下部分文件，只有 done 结果可消费。对同一池活动作业显式 out、before、after、scene 文件路径做规范化冲突检查，写入与相同或嵌套路径读写互斥。不会为外部进程、材质引用、历史文件加锁。只接收可信本地请求，进程隔离用于故障恢复，不提供安全沙箱。

## 进程、缓存与设备

- Python `Pool(workers=4, memory_mb=4096, cache_slots=2, gpu_indices=[0])` 为每个指定设备分配独立进程。先运行 devices 查看可见索引。默认只建一个 GPU 槽并继承进程环境。显式选择时只在子进程设置设备掩码，保留父进程已有的可见范围。按主模块保护导入 GPU 库。设备编号用于调度，进程内张量可能显示本地序号 0。用同一个队列入口协调独立进程，多个互不相干的池无法互相限流。
- `OS_RENDER_GPUS=0,1` 可为 pool CLI 指定可见设备。只有一块卡时使用 0 或默认行为。GPU 槽严格串行，同一设备可以保留场景及编译结果。query 使用 CPU 双精度，auto 路由到 CPU，显式 cuda 被拒绝。GPU 任务完成后检查 result.backend 与 fallback。
- `cache_slots` 或 `OS_RENDER_CACHE_SLOTS` 是每个进程对匿名不可变场景保留的 Session 数，默认 1，最多 16，0 禁用。仅适用于 render、query、scan、observe、dataset、best、estimate、validate，可带只改位姿的 patch、timeline。调度优先已持有场景的空闲进程，再考虑有容量的进程。命名会话的固定归属优先。作业回复的 cache_hit 来自实际工作进程。stats.workers 给出 resident、cache_hits、cache_misses、gpu_index、guard。工作进程被替换后清空驻留记录。
- 设置 `worker_limit_mb` 或 `OS_RENDER_WORKER_LIMIT_MB` 另加硬限制，每 MB 按一百万字节。Windows Job Object 约束进程提交量，Linux RLIMIT_AS 约束虚拟地址空间。它们均不直接限制显存，需给 Python、驱动、内存映射和原生线程留空间。限制过低会触发内存异常甚至进程崩溃。进程守护在父进程退出时停止本池子进程。大任务与小任务混跑时监测实际峰值再选择上限。

## Python 复测

使用主模块保护运行以下脚本，Windows spawn 需要此保护。每批 8 帧、36 个盒体、320×240、完整默认输出。Win x64 Python 3.12.6 在 7e38926 基线上实测单 CPU 槽冷批 0.904 秒，热批 0.627 和 0.643 秒。双 CPU 槽冷批 0.690 秒，热批 0.329 和 0.339 秒，热批平均吞吐约从 12.6 到 24.0 帧每秒。只计提交到全部完成，不含临时目录清理。该早期基线只使用 CPU。本版 GPU 记录见 [验收](ACCEPTANCE-0.3.md)。复测时显式核对实际输出配置。

```python
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from os_render.jobs import Pool

if __name__ == "__main__":
    scene = {"objects": [{"id":str(i), "box":[2,2,2], "translate":[3*(i%6),3*(i//6),0]}
                         for i in range(36)]}
    for n in (1,2):
        with TemporaryDirectory() as tmp, Pool(workers=n) as pool:
            for phase in range(3):
                t = perf_counter()
                ids = [pool.submit(dict(scene=scene, size=[320,240],
                                   out=str(Path(tmp) / str(phase) / str(i)))) for i in range(8)]
                results = [pool.wait(k) for k in ids]
                assert all(r["status"] == "done" for r in results), results[0]
                print(n, phase, round(perf_counter()-t, 3), sorted({r["pid"] for r in results}))
```

## 同一基线上的独立修订

使用相同的不可变场景句柄提交多个无命名会话的独立请求。默认每个工作进程缓存 1 个这样的基线，可设 `cache_slots=0` 禁用。优先选择已有该场景的空闲工作进程。若它仍在工作，其他空闲进程可以并行打开共享映射。命名 Session 的固定分配和顺序不变。

只改 translate 或 matrix 的 patch、同一基线上的位姿 timeline 可从缓存分出独立修订。每个请求从原始基线开始，互相看不到对方的变更。同一请求中的时间线仍然累积修改。保留工作进程内的 GPU 分配，下一次读取前更新上次改变及本次需要的顶点。改变材质、可见性、拓扑、资产或切换场景时不走该分支路径。

在支持的 NVIDIA 设备上，工程首交对至少 256 个对象、524288 个三角形的场景尝试分组。按对象边界切分，目标步长为 262144 和总三角形数除以 48 向上取整的较大值。最多 48 组。局部运动若没有改变全局归一化范围，优先更新命中分组。`gpu_update.strategy` 给出 build、reuse 或 vertex_patch，`acceleration_groups` 给出 count 与 changed。拾取仍使用来源三角形编号。高精度查询请使用 CPU float64。单个大网格、范围改变或缓存被淘汰时可能全量重建。

池的 `cache_hit` 表示命中工作进程内的基线，单帧 `scene_reused` 描述会话内的使用情况，二者不能互换。CPU/GPU 分离的工作进程会各自首次加载场景。跨进程共享的是校验过的只读文件页。显存和 Python 名称索引按进程计。
