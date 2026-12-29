# 自动观测、空间查询和数据集

通过 Session.request 或 os-render serve 依次提交以下 JSON 行，使用独立的输出目录。场景单位为 mm。

```jsonl
{"op":"load","scene":{"objects":[{"id":"case","box":[6,5,4]},{"id":"core","box":[2,2,2]}]}}
{"op":"observe","id":"core","size":[160,120],"out":"out/bench/observe","probes":18,"max_images":2,"context_bytes":4096}
{"op":"query","rays":[{"origin":[0.25,0.1,5],"direction":[0,0,-2],"max_distance_mm":6}],"out":"out/bench/query"}
{"op":"dataset","count":4,"size":[160,120],"out":"out/bench/dataset","outputs":["rgb","depth","object"]}
```

## 在多个视角中寻找证据

~~~jsonl
{"op":"load","scene":{"objects":[{"id":"plate","box":[8,6,1]},{"id":"post","radius":1,"height":2,"translate":[2,0,1.5]}]}}
{"op":"scan","size":[320,240],"device":"auto","targets":["post","plate"],"views":[{"view":"iso"},{"view":"top"},{"view":"front"}],"max_views":2,"min_pixels":8,"out":"work/scan"}
~~~

scan 限未剖切的、不透明、无贴图 solid。给 1 至 64 个相机和最多 128 个不重复目标，省略目标时取屏幕覆盖最大的实例。优先令更多目标达到 min_pixels，再选新增投影面积大的视角。候选像素按三角形内部的最小重心权重评分，默认以双精度原始几何重新验证。选中视图保留完整 camera 和原候选序号。结果中的 view 引用原候选序号。readback_bytes 仅统计 CUDA 统计量回传，每个显式目标每个视图 24 字节，自动发现另取每实例 4 字节计数。它不包含几何上传、张量导出或文件写入。

只消费 pick.status=ok 且 id 匹配的证据。visible 指屏幕候选存在，仍可能歧义。not_seen 可以是被挡住、面积不足或视图预算不够。允许通过 observe 追查。verify=false 省略几何核验，不能据此生成唯一 CAD 选点。max_probe_pixels 默认 3200 万，最高 2.56 亿，限制所有候选视图的像素总数。

## 选点与变化区

- pick 使用已生成的 out。pixel 是一个整数坐标对。改用 pixels 可一次查询 1 至 4096 个坐标，顺序和重复点都保留。示例为 `{"op":"pick","out":"work/a","pixels":[[11,23],[80,42]],"report_dir":"work/evidence"}`。完整帧共享一次 hits.npz 读取，轻量帧用相同场景重新发射中心射线。后者需要同会话或提供 scene。完整帧额外提供 scene 时也检查修订。重放其他姿态会报 STALE_FRAME。封口重查需要 hits。
- 批量回复含 backend、counts 和 results。最多返回 max_candidates 个歧义层，范围 2 至 128，默认 8。超出时保留候选总数 candidate_count 并标记 truncated。报告超长时请给独立 report_dir，读取返回的 manifest 即 picks.json。不要写入成品目录。直接 API `pick(path,x,y)` 只读取 hits。
- compare 使用两个相机和尺寸一致的帧目录 before、after。可选 channels 为两帧共有的 rgb、object、depth 子集。depth_atol 默认 1e-9 mm。按稳定 id 映射每帧序号。返回像素并集数量、变化 bbox、分通道像素数及涉及对象的前 top 项，默认 8。可用同一正交 camera、原始 size 和 region=bbox 加 scale 请求局部放大。结果是两帧可见变化，不能证明被遮挡的内部没有变动。不同展示噪声应使用几何通道单独核验。

## 观测

id 或 target 指定单个可见对象。先试正交轴向与斐波那契球面视角，每轮 probes 为 1 至 128，默认 18。probe_size 指低分辨率探测的长边像素数，默认 80，可选 16 至 256。统计目标投影、最近几何命中和前八个主要遮挡者。若最佳可见比例低于 60%，自动尝试从目标最近支撑平面向外剖去遮挡，仍不足则尝试隔离目标。reveal=false 只观察原景，studio 模式须指定该值。

从目标网格按面积均匀抽样 4096 个点，固定随机种子。判断样点所落像素的最近三角形是否和来源相同。贪心选择新增覆盖比例加上四分之一的可见像素占图比例最大的方向，最多输出 max_images 张图，范围 1 至 16。estimated_coverage 是所选视图合计的样点覆盖估计。小三角形、轮廓、重叠、透明和亚像素遮挡会造成偏差。覆盖率包含展示剖切或隔离后的视图，不能直接解释为实际可见面积。观察报告按 natural、cut、isolate 记录每个候选的处理方式，原场景保持不变。

### 验证自主观察程序

源码与完整离线包的 `examples/check_observer.py` 只依赖 Python 标准库，使用公开的能力发现和 JSON 行接口。默认用当前解释器的安装版。另可用 `--argv` 传递已验证部署回复中的 `install.command` JSON 数组，路径使用绝对路径。每轮指定一个新目录。

~~~text
python -I -B -S examples/check_observer.py run/observer-cpu --cases 48 --seed 9231 --device cpu
python -I -B -S examples/check_observer.py run/observer-cuda --cases 48 --seed 9231 --device cuda
~~~

程序生成尺寸、位置、稳定 ID 和观察方向次序不同的封闭壳体。每个样例仅打开一侧。调用 scan 自动选择方向，再用未混合的几何命中复核目标、表面坐标和深度。关闭所有开口后，程序验证旧帧选点被拒绝，按 not_seen 的 next 调用 observe，并确认剖切或隔离没有改变原景。切换开口后重新选点，最后引入完全重合的副本，检查不能返回唯一命中。

`--device cuda` 要求 scan 和工程帧实际运行在 CUDA 上。选中像素仍用 CPU 双精度复核，遮挡追查由 observe 执行。结果汇总为 `report.json`，逐例数据在 `cases.json`。回复字节数计入换行，单独读取的几何文件和观察清单不计入。

## 半直线

query 始终走 CPU 双精度，device 只允许 cpu 或 auto。每次 1 至 4096 条，方向自动归一，双面、含起点，按世界距离排序。查询范围可逐条设置 max_distance_mm。包围盒筛选后分块求交。layers 默认 8，范围 1 至 128。count 为命中三角形数，可能超过返回上限。共边也分别计数。最近命中有边界、重合、透明或可能共面时保守报告 ambiguous。共面检测仅到包围盒内的支撑平面，可能误报。退化三角形跳过。直线穿过玻璃不发生折射。机械精度和修订有效性须回到 CAD 引擎验证。

## 数据集

views 可给定 1 至 512 个相机字典，省略则按 count 在球面上生成正交相机，默认 8。必须输出 object。mask_format 默认 auto。至多 65535 个可见实例或显式 png16 时，每帧 instances.png 是 16 位单通道整数，0 代表背景，其他值为 data.npz 中 object 加一，对应 dataset.json 中的 instances 字典。boxes 为可见像素左闭右开界框，完全遮挡者省略。world_to_camera 为世界到相机的 3×4 矩阵，相机轴向右、下、前。projection 乘世界齐次列向量后除以末分量得到像素中心坐标，正交投影末分量恒为 1。位姿逐帧记录的是相机，场景保持同一修订。分割使用几何首层，和透明或折射的最终显示可以不同。

超过 65535 个实例时 auto 选 npy32，也可显式请求。强制 png16 而标签过宽将报错。npy32 目录含每帧 uint32 instances.npy 和 boxes.npy，后者每行依次为标签、x0、y0、x1、y1。根目录中 classes.npy 与 poses.npy 分别是 uint16 类别表与 float64 局部到世界 4×4 矩阵表，均按标签直接索引，行 0 留给背景。实例信息用 `frame_objects(frame_folder)[label-1]`。class_id 在 0 到 65535 之间，0 表示未分类。存在非零类别时还输出每像素 classes.png。object 数据的背景仍为 -1。视图间实例顺序固定，不同修订间请按 id 匹配。

## 预算和实测

context_bytes 限制单次返回的 ASCII JSON 字节数，默认 4096，不计换行。完整数据见 out 下同名 JSON。query 省略 out 时超预算报错。若存在 .incomplete-observe 或 .incomplete-dataset，不能使用对应目录中的旧报告。超时和取消采用协作检查，内存按估值限制。局部裁剪和手工剖面另用 render。

在 Windows x64、Python 3.12.6、基线 7e38926 的独立环境，直接调用 handle，场景已载入，使用上述尺寸与路径。单次顺序实测 observe 0.393 s，两个剖切方向覆盖估计 92.97%，回复 1247 字节。query 重复上述射线 256 次，去掉距离上限，0.051 s，回复 130 字节。dataset 四视图 0.161 s，回复 2856 字节。基线 frame 保存完整数组。集成后的按需输出和机器负载会影响结果。回归命令为 python -m unittest discover -s tests -p test_observe.py。
