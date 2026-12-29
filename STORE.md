# 不可变场景、跨进程复用与结果索引

`scene_id` 是输入清单的 SHA-256，`geometry_id` 是某一修订的可见几何、材质和来源验证值。作业签名还包含构建指纹和请求。三者用途不同。场景库和持久队列必须使用两个独立的可信本机目录。工作进程可以不同，路径须在这些进程里指向同一文件。

## 一次发布，多方使用

~~~python
from os_render import Session, store
from os_render.durable import Queue

if __name__ == "__main__":
    h = store.publish({"objects":[{"id":"post","radius":3,"height":2}]},
                      "scene-library")["scene"]
    assert store.verify(h)["verified"]
    with Session() as s:
        meta = s.request(dict(op="prepare", scene=h, spatial=True, memory_mb=2048))
        first = s.request(dict(op="scan", targets=["post"], size=[240,160],
                               device="auto", out="work/scan"))
    jobs = Queue("render-queue")
    batch = jobs.submit_many([
        dict(scene=h, camera=dict(view=d), outputs=["object","depth"],
             storage="npy", object_table="auto", size=[320,240], memory_mb=512)
        for d in ["iso","top","side"]], agent="inspection")
    report = jobs.drive([j["job"] for j in batch["jobs"]], memory_mb=1536)
    assert report["counts"] == {"done": 3}
~~~

CLI 提供 `publish SCENE STORE`、`verify STORE SCENE_ID`、`prepare STORE SCENE_ID`、`store_info STORE`、`store_prune STORE`。需要自选预算或空间索引用请求文件或 `serve`。用 `op=publish` 加 `store` 和 `scene`，或在已载入的 Session 中省略 scene 以发布当前修订。返回 `scene` 是只含绝对路径 `store` 和 64 位小写十六进制 `scene_id` 的对象。只传这个对象，不能用完整发布回复代替。`op=store_info` 汇总各子目录文件数、字节数与未完成的临时文件数。`verify` 重新读取清单及所有依赖并校验哈希，派生缓存单独在使用时验证。verify.objects 等于 nodes，包含 group_nodes、hidden_objects 和 renderable_objects。与 validate.objects 对照时使用 renderable_objects。

## 缓存的边界

|位置|内容与生命周期|
|---|---|
|`blobs` 与 `scenes`|先提交数组与纹理，再原子发布规范化清单。数组为不含 pickle 的 NPY。相同输入可并发重复发布。清单及依赖是复现依据。|
|`prepared`|可选 `op=prepare` 的世界顶点、合批索引、矩阵、分区及几何摘要。由场景与几何编译环境共同定址。已准备的场景在新 Session 自动校验并以只读 mmap 打开。|
|`spatial`|`spatial=true` 或首次 query 等需要时生成。绑定世界几何、分区及索引算法。校验、几何回查与限制见 [SPATIAL.md](SPATIAL.md)。|
|每个工作进程|独立的对象元数据、投影、GPU 上下文、着色与局部修改。`cache_slots` 限制匿名不可变场景的驻留数，命名 Session 另计。不同进程共用磁盘文件及操作系统文件页，不共享 CUDA 指针。|
|`results`|队列独立发布的不可变结果。复用依赖请求、构建与文件完整性。相同 scene_id 上不同相机或通道是不同任务。|

- 在首次读入和文件指纹变化时复核依赖，热路径缓存大小、文件时间及 inode 对应的摘要。库按只读使用，禁止原地修改文件、通过外部程序换入同名文件或让不同机器指向同名异物。来源信任独立于哈希校验。
- `prepare` 在同一键上使用本地文件锁，首个进程生成，后续进程复核。只有单资产、至少 256 个可见实例、无父子层级和一般矩阵、仅平移时走批量初建。其余场景走通用编译。首帧不需要提前 prepare。收益主要来自多个常驻进程重复读同一大场景。构建时间、首次映射与热帧须分开计。
- `patch` 改动的是会话私有修订。小批平移或仿射编辑可复用拓扑，保留未改子树的记录，更新受影响的投影块并重算空间索引的相关叶与祖先。小批位姿在世界顶点与 BVH 上使用稀疏覆盖，连续数组消费者按需物化。移动比例大、拓扑变化或包围范围变化时可能重建。CPU 几何回查最终仍使用原始编号及双精度三角形。原始机械观察包禁止 patch。
- 新修订的 `scene_id` 为空。若需跨进程复用，重新 publish。`snapshot` 保留可能指向外部资源的引用。会话回滚只恢复内存状态。结束使用时调用 `Session.close()`、退出上下文或发 `unload`。外部持有的数组、CUDA 张量和底层运行时缓存仍可能存活。避免在有读者期间移动库或回收其文件。没有后台清理服务。

## 冷启动与磁盘预算

- prepare 返回 `codec_id`、`cache_key`、`created`、`bytes`、`record_bytes` 和可选的 spatial。几何缓存键使用场景内容、几何编译与索引代码、Python 运行时及相关依赖。相同运行时的核心包和 Studio 包可复用。调度或 CLI 的单独更新不会让几何缓存作废。队列成品依然绑定完整构建。
- `prepared/*.pack` 存储世界缓冲、每个实例的顶点与三角形范围、变换和一组连续的几何摘要。至少 4096 个单资产平移实例、对象字段仅有 id、asset、translate 和可选 class_id 时，可额外创建 `.rows`。它在清单内索引每行的位置，复用名称、分类及压缩标签。加载时校验源清单和这两份派生物，索引不适用时走通用读取。进程各自维护名称到行号的映射。
- `store.prune(root)` 或 `os-render store_prune STORE` 默认只估算。用下列请求在 serve 中检查 2 GB 预算。`recognized_bytes` 只统计具有匹配文件名、文件头、长度与普通锁文件的 pack 组。`protected_bytes` 包含当前几何编译环境的全部场景、显式保留键及近期写入的数据。`projected_bytes` 是本计划执行后的预计值。`within_budget=false` 时检查 protected_bytes、busy_or_changed 和 ignored_packs。

~~~jsonl
{"op":"store_prune","store":"scene-library","budget_mb":2000,"min_age_seconds":604800,"dry_run":true}
~~~

- 同一库若供多种安装使用，传 `keep` 数组列出其他安装正在使用的 cache_key。明确传 `dry_run=false` 才执行回收。按最近写入时间从早到晚选择不兼容组，默认保护最近 7 天，默认目标 0 MB 表示尽量回收满足条件的组。锁冲突、文件变化、链接和未知格式会跳过。即使部分操作失败，也可重新估算和执行。不会清除场景、资源、空间索引、锁、任务、结果、未知临时文件。已打开映射可能推迟磁盘空间的实际释放。仅用于可信本机目录。

## 帧内标签索引

`object_table` 可选 `inline`、`indexed`、`auto`、`shared`。直接 Session 默认 inline 兼容已有程序，`frame.json.objects` 是对象数组。持久队列的 render、observe、dataset 默认 auto，在至少 256 个可见对象时改用 indexed。`os_render.frame_objects(folder)` 统一解析这些格式，返回可按整数或切片读取的序列。标签按帧内序号索引，数据集掩码先减一，背景跳过。不要使用像素编号跨帧匹配。

indexed 帧的 `frame.json.object_index` 记录 format、file、count、block_rows、offsets、sha256。`objects.bin` 是连续 zlib 数据块，每块解压后为 ASCII JSON 对象数组，除最后一块外均含 1024 个元素。先校验整个文件哈希。对行 i，用 `divmod(i,1024)` 得块号 b 和块内序号，取字节区间 `[offsets[b],offsets[b+1])`，按 zlib 解压和 JSON 解码。库函数只缓存最近一次解码块。成品目录自包含这份表。选择 indexed 可缩短大帧元数据的重复编码、发布和拾取时间。

## 共享标签与增量时间线

`object_table="shared"` 仅在 views、timeline 或 dataset 的批次级使用。根目录一次性保存 `objects.index` 和 `objects.bin`。前者是 indexed 的元数据。各帧的 object_index 使用 `os-render/batch-index/1`，只引用父目录中的 objects.index 并记录其 SHA-256 与行数。时间线每步只能对既有对象做 translate 或 matrix 补丁，保证所有帧的标签顺序一致。frame_objects、pick 和 compare 会验证并读取共享表。若需单帧独立保存标签，用 indexed。

`timeline` 的 `snapshot_storage` 默认 full。选 delta 时 `timeline.bin` 是 zlib 压缩的 `os-render/timeline/1` JSON，包含 base 和有序的 patches。每帧 scene.json 仅记录 `os-render/frame-ref/1`、从零开始的帧号与归档 SHA-256。传给 `scene` 即可重放至该帧。读者同时需要父目录的归档。不可变基线按句柄记录，请保留原库。内联基线若引用纹理或数组也要保留相应文件。独立快照或修改标签时可以分别关闭这两项优化。

~~~jsonl
{"op":"render","scene":{"objects":[{"id":"body","box":[4,2,1]}]},"size":[80,60],"outputs":["object","depth"],"storage":"npy","snapshot_storage":"delta","object_table":"shared","timeline":[{},{"patch":{"body":{"translate":[1,0,0]}}}],"context_bytes":512,"out":"batch"}
{"op":"pick","out":"batch/1","scene":"batch/1/scene.json","pixel":[40,30]}
~~~

render 的 `context_bytes` 可取 128 至 10000000。多帧 render 或单帧带此参数时完整 JSON 回复写入 `out/render.json`。超出预算返回 `truncated=true` 和 `manifest`，空间允许时还包括 count、backends、fallback_count、checkpoints、size 等字段。预算连路径都容不下则在渲染前报 CONTEXT_LIMIT。队列中该限制只针对 result，外层作业与发布信息另计。直接调用失败或中断时注意 `.incomplete-render` 标志。用 `capabilities timeline` 获取完整复算样例。

## 可见性和投影复用

请求 `outputs=["visibility"]` 时，CPU 对每个对象计算可见像素和完整投影像素。可见像素按第一表面计，所有深度层中同一个对象重复覆盖同一个像素仅计一次投影。完全重叠且同深度时，图像的前景按较小的帧内对象编号决胜。遇到测量歧义仍需检查 pick 或 query 的状态。透明物体按几何表面计数，未乘不透明度。

对至少 256 个可见对象且实际采用 indexed 或 shared 的帧，计数写到 `visibility.npy`。`frame.json.visibility_index` 记录格式 `os-render/visibility/1`、文件名、行数、列名和 SHA-256。按 `frame_objects` 顺序保存 N×2 的小端 uint32，两列为 pixels、projected。直接读取 NPY 时禁用 pickle，先校验文件摘要。小表和 inline 仍按 id 记录在 frame.json.visibility。统一读取方式如下。

~~~python
import numpy as np
from os_render import frame_objects, frame_visibility

items = frame_objects(folder)
counts = frame_visibility(folder)
pixels, projected = counts.T
fraction = pixels / np.maximum(1, projected)
covered = np.flatnonzero((projected > 0) & (pixels == 0))
occluded_ids = [items[i]["id"] for i in covered[:8]]
~~~

只查 visibility、至少 2048 个对象且无剖切时，可在同一工作进程内缓存每 1024 个对象组成的投影块。固定相机下更新旧、新投影涉及的像素，在相交分块中恢复解除遮挡的对象。不同任务的同一只读句柄也能命中。块内保留最近层，缓存样本行上限为四幅全屏加 65536，且只用声明内存的八分之一存放这些行。超出后完整流式计算，不截断投影。文件页、相机缓存、工作缓冲与输出数组分别占用内存。显式要求 hits 时仍需保留多层交点并满足片元预算。


## 直接写出的中断语义

多帧 render 在首个共享文件和首帧之前先设置 `.incomplete-render`。成功提交 `render.json` 和 `.os-render-batch` 后才解除标记。这个小型批次记录保存 kind 和 count，编号范围为 0 到 count−1。observe 与 dataset 分别使用 `.incomplete-observe` 和 `.incomplete-dataset`。如果直接调用失败，禁止消费整个批次。可在同一个专用目录重发完整请求。成功重试后不再使用的旧子目录可能仍在，按批次记录确定当前有效帧。旧快照不能作为后来 views 的依据。程序读取时，frame_objects、frame_visibility、pick、compare、快照解析及深度叠加都会检查未完成标志。每个输出根目录只分配给一种操作和一个写者，不可一边读取旧成品一边覆盖。需要并发发布与进程崩溃接管时用持久队列。
