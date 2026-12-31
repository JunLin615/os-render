# OS Render 0.3.3

面向 Agent 和程序的本机无头渲染与几何回查。Windows 和 Linux x64 均可从离线文件启动。不需要显示器、网络、OS Mech、OS Optics 或模型服务。核心只需要 CPU。GPU 为可选的 CUDA 后端。

大装配连续观察可在同一会话复用 Studio 原生几何。指定 [固定布光](STUDIO.md) 后相机可独立移动。机器可从每帧的 `studio_plan` 读取灯光模式、重建组数与缓存命中层级。

长序列和多进程优先执行 `os-render queue run ROOT REQUEST.json`。调用方提供普通请求，队列保管场景、帧进度与结果。等待 `status=done` 后读取回复中的 `out`。不同进程的同卡 GPU 操作按帧协调。使用同一个本地队列还能合并重复工作。详见 [持久队列](DURABLE.md)。

使用[共享场景库](STORE.md)或由队列导入场景时，工作进程需要在库目录内创建硬链接，才能原子地发布不可变文件。请使用支持硬链接的本地文件系统，并确认沙箱允许这一操作。仅能写入普通文件时，可用下方的 `serve` 示例直接提交内联场景。

## 从 PyPI 安装

建议用 CPython 3.12 x64 和独立虚拟环境。安装核心后就能验证 CPU 渲染并获取可执行请求。

~~~sh
python -m pip install os-render
os-render doctor --device cpu
os-render capabilities scene
~~~

需要路径追踪时，使用 `python -m pip install "os-render[studio]"`。使用 CUDA 前先运行
`os-render doctor --device cuda` 验证本机驱动和设备。Linux 的 Studio 和 CUDA 尚未完成验收。
要复现本版，可指定 `os-render==0.3.3` 或 `os-render[studio]==0.3.3`。

## 从源码启动

本仓库提供源码、协议、示例和测试。以下命令从仓库根目录执行，使用 Python 3.12 和 uv 创建独立环境，验证 CPU 后端并取得机器可执行示例。

~~~text
uv sync --frozen --python 3.12
uv run --no-sync os-render doctor --device cpu
uv run --no-sync os-render capabilities scene
~~~

读取 `capabilities scene` 返回的 `requests` 数组，将每一项编码为一行 JSON，依次发给同一个 `uv run --no-sync os-render serve` 进程。示例依次验证场景、渲染、选点和卸载。输出写入 `out/scene`。只处理可信本地请求和资源，并为不同作业分配独立目录。

如需离线路径追踪或 CUDA 加速，执行 `uv sync --frozen --python 3.12 --extra studio`。可用 `uv run --no-sync os-render doctor --device cuda` 验证实卡。在已有独立虚拟环境中也可用 `python -m pip install .` 或 `python -m pip install ".[studio]"` 安装。

## 已有离线包时启动

预构建的安装包和大型渲染结果不随源码提交。以下步骤适用于已取得相应离线包的环境。

离线完整包先读 `START.json`，单平台包可直接用下列命令。0.3.3 的 Windows 免安装与平台离线 ZIP 均带有 `pose_batches.py`、[正交大图客户端](TILED.md) 和 [GPU 批量选参客户端](PROFILE.md)。这些脚本与 wheel 分开分发。完整包内的 `verification.json` 记录当前构建与验证范围。

从 [最小机器调用](QUICKSTART.md) 开始。免安装 Windows 包内运行 `python.exe -B -m os_render capabilities`。离线 wheel 包在匹配的 CPython 3.12 x64 上执行以下命令，取成功回复的 `install.command` 作为 argv 前缀。

~~~text
python -I -B -S bootstrap.py --layout unpack --device cpu --plan
python -I -B -S bootstrap.py --layout unpack --device cpu --env ./runtime
~~~

把 `--device cpu` 换为 `--device cuda` 以安装并实测 CUDA。允许 CPU 回退用 `--studio --device auto`。使用 unpack 不需要 pip 或虚拟环境。只使用可信分发物和专用目录。Linux 离线包目标为 glibc 2.28+。本版安装、兼容性与复算范围见 [0.3.3 验收](ACCEPTANCE-0.3.3.md)。百万实例和原生场景复用基线见 [0.3.2 验收](ACCEPTANCE-0.3.2.md)。安装兼容性另见 [0.3.1 记录](ACCEPTANCE-0.3.1.md)。大场景的原始压力测试和独立验收见 [0.3.0 记录](ACCEPTANCE-0.3.md)。

- `os-render capabilities` 返回操作和主题清单。用 `os-render capabilities compare` 等按需读取可执行请求。命令参数由 entry 指定，requests 逐行发送。单次文件用 `os-render request.json`。错误读取 code、message、retryable、action。
- `os-render doctor --device cpu` 或 `--device cuda` 用实际渲染验证依赖。设备清单用 `os-render devices`。单会话发到 `os-render serve`，一个请求对应一行 JSON，失败后能继续。Python 单写者使用 `with Session() as s` 和 `s.request(q)`。结束时 unload 可释放会话对场景、映射和缓存的引用。
- 多个无关进程优先用 [持久队列](DURABLE.md) 的 apply、apply_many 或 submit_many + drive。持久任务由队列分配目录。低延迟、会话内补丁和取消用 [内存作业池](JOBS.md)。一个输出目录只允许一个写入者。
- 大场景先 [发布共享句柄](STORE.md)，可选 prepare 和 spatial。自主查找与证据输出见 [观察](OBSERVE.md)、[空间索引](SPATIAL.md) 和 [科学路径](PATHS.md)。离线高采样与分块续算见 [Studio](STUDIO.md)。

以下请求依次发给同一个 serve。最后一行需要 Studio 组件。

~~~jsonl
{"op":"load","scene":{"objects":[{"id":"shell","box":[20,15,10]},{"id":"pin","radius":2,"height":6,"class_id":7}]}}
{"op":"observe","target":"pin","size":[320,240],"max_images":2,"max_image_pixels":153600,"context_bytes":900,"out":"out/look"}
{"op":"query","rays":[{"origin":[0.1,0.2,15],"direction":[0,0,-1]}],"layers":4}
{"op":"dataset","count":4,"size":[320,240],"seed":42,"randomize":["camera","exposure","light"],"storage":"npy","out":"out/ds"}
{"op":"render","mode":"studio","device":"auto","vram_mb":2048,"outputs":["rgb"],"out":"out/photo"}
~~~

## 通道与调度

- 省略 outputs 保持完整输出。可选 rgb、linear、object、triangle、face、world、normal、depth、weights、cap、hits、visibility。只选 rgb 生成 PNG 与 frame.json。只选 visibility 无图。studio 只选 rgb/linear 跳过工程缓冲。读取 files 清单，勿按旧目录中残留文件推断通道。frame.json 始终生成。
- storage 为 npz、compressed 或 npy，最后一种按通道生成可 mmap 的 NPY，显式 hits 仍为 NPZ。compare 可读取 NPZ、NPY 和单颜色 PNG。对齐完整 camera 和 size，按共同的 rgb、depth、object 通道及稳定实例 id 比较。用 object_table=auto 将 256 个及以上可见对象的元数据改存分块索引，统一通过 frame_objects(folder) 取表。可见性按相同行号用 frame_visibility(folder) 取可见和投影像素计数，格式及增量更新见 [STORE.md](STORE.md)。几何可用 mesh_npy={"vertices":"v.npy","triangles":"f.npy"} 传入只读浮点 64 位顶点与整数索引，映射文件在会话内保持不变。外部引用相对进程工作目录。
- 无 hits 的轻量帧，op=pick 可在同会话或附上原 scene 通过几何身份校验后重新投射一条 CPU 双精度射线。封口需完整 hits。Studio 的折射和采样边缘不承诺唯一几何对应。相机外点、透明、三角边界、共面和深度并列均应核实状态。
- device 默认 cpu。cuda 严格请求 GPU。auto 允许 CPU 回退。工程 GPU 路径用 Mitsuba/Dr.Jit 首交查询，仅限不透明无贴图 solid、无剖切且显式省略 hits、visibility、cap。九个首交通道可在 GPU 计算。Python 通过 Session.device_frame(q) 获取支持 DLPack 的 CUDA 数组，include_ids=false 可省略拷贝实例表。CPU 保留完整几何证据。自动选择偏向小图及精度敏感工程帧用 CPU。studio 用 GPU 路径追踪时完整机器通道仍在 CPU 生成。
- 输出 backend、fallback、passes、compiled_reused、reused 和 vram_budget_mb。按最近一次 nvidia-smi 可见首卡的可用显存保留 512 MiB 裕量并估算采样批量。驻留首交几何分别估算全量预算和新增分配，vram_mb 仍限制总量。未探测到时假设 2048 MiB。预算为启发式，不能硬限制进程内存或保证显存不溢出。自动分批会改变种子序列，严格复算须固定设备、实际 passes 和可用预算。
- dataset 支持每实例 class_id=1..65535，0 留作未分类或背景。分类标签路径按数据集清单读取。大表使用 classes.npy。manifest 含局部到世界变换、标定和可见包围框。randomize 支持 camera、light、background、exposure，按 seed 重放。camera 会覆盖给定视角，Studio 不接受工程光照和背景随机化。几何掩码基于最前表面，不代表折射后的真实光路。

## 大批量运行

- 首次调用 `capabilities store`、`capabilities queue` 与 `capabilities timeline` 获取可执行样例。上游发布不可变场景后，CPU 环境可用 `prepare` 预热相同几何编译环境的 GPU 工作者。复用条件和过期派生缓存的回收计划见 [STORE.md](STORE.md)。
- 同一底图的独立位姿请求可用 `apply_many`。每个请求指定同一个 scene 句柄与各自的 patch。批内请求互相独立，不能把前一请求的修改当成后一请求的基础。需要累积修改时用 timeline。
- 多视角、固定标签时间线或数据集可显式设 `object_table="shared"`。时间线可另设 `snapshot_storage="delta"`。保留完整批次目录以及原始句柄依赖。单帧或批量 render 可用 `context_bytes` 限制 JSON 回复，取 `manifest` 读取完整 render.json。遇到 .incomplete-render 或 .incomplete 不得消费未完成结果。队列只消费 done。
- 检查实际返回的 backend、fallback、gpu_update、acceleration_groups 及 size。固定相机比较与多角度查找要分别设置视角。GPU 的首交结果适合批量观察，精确几何或歧义用双精度 query 和可信上游模型复核。

## JSON 机器协议

os-render request.json 执行单个请求，失败退出 2。os-render serve 每行一个 JSON 请求，每行一个结果，错误返回 status=error、error、message，进程继续。路径相对当前目录。Python 入口为 from os_render import Session，然后 s=Session() 和 s.request(q)，失败抛异常。

    {"op":"render","scene":{"objects":[{"id":"deck","box":[10,6,1]},{"id":"pin","radius":1,"height":3,"translate":[2,0,2]}]},"camera":{"view":"top","span":10},"size":[400,300],"out":"out/demo"}
    {"op":"pick","out":"out/demo","pixel":[262,147]}
    {"op":"render","patch":{"pin":{"translate":[-2,0,2]}},"camera":{"view":"top","span":10},"out":"out/moved"}

- scene 可为内联对象、JSON 路径、原始 os-mech/observation/1、OBJ/STL/PLY/GLB/glTF 路径。交换网格只取几何，数值按 mm 解释，单位换算和外部资源由调用方负责。原始观察包禁止 patch。op=load 装载，op=snapshot 以 out 文件保存当前场景。patch 按字符串 ID 浅替换字段。进程内复用，换进程请重新加载快照和 frame.json 的 camera。
- os-render/1 右手 mm。objects 中 id 唯一，box 为居中三边长，sphere 为半径，height 与 radius 为 Z 轴圆柱。通用 vertices 和 triangles 从零起 CCW。curve 折线、segments 线段对、points 点集、vectors 的每项为起点与增量，radius 控制显示粗细。assets 字典共享几何，实例用 asset 引用。group=true 可作父节点，parent 指向父 ID，matrix 为行列排列的 4×4 仿射矩阵左乘列向量，translate 在父系追加位移。hidden 隐藏自身。material.color 为线性 RGB，alpha 控制工程透明，kind 可选 metal/plastic/glass/diffuse。详见 STUDIO.md。
- camera 可给 view 或 eye,target,up,span,perspective。span 是目标处垂直视宽。focus 指定构图对象。views 为多相机字典数组。op=best 加 id 按七视图中心采样可见像素数选视角。固定比较必须复用第一次返回的完整 camera 和 size。op=compare 传 before,after 两目录，返回左闭右开 bbox、各通道变化量和受影响的对象。指定独立 out 存 diff.png。省略时写入 after，若处于队列成品内则只返回统计。
- mode 默认 solid，outline 轮廓，hidden 可见网格线加轮廓，wire 线框，xray 透明，heat 需各对象每顶点 values 在 0 到 1，studio 离线。clip=[nx,ny,nz,d] 保留 n·p≤d，cap=true 只用于封闭实体且眼在裁去侧。dimensions 为世界点对数组，crop 为左上右下像素框。timeout 秒、cancel 文件存在即取消、memory_mb 预估、max_pixels 默认百万，一般最高四百万，Studio 只选 rgb 或 linear 可到 16,777,216。layers 默认合成前 8 层。
- frame.json 含相机、设置和内联 objects 或 object_index。data.npz 无 pickle，按 [y,x] 读取 linear,rgb,world,depth,normal,object,face,triangle,weights,cap。整数像素为中心，左上 (0,0)，右下方向增长，深度为沿相机前向的 mm，世界单位面法线。object 是帧内实例索引，用表中 id 跨帧关联，object==i 即分割掩码。背景 -1 或 NaN，缺面号 -1。hits.npz 按 pixel=y*width+x 和 depth 排序，保留各层。visibility 为最前中心命中数除以该物体在图内独立覆盖数。op=project 传完整 camera、size 和 points，返回 x,y,depth。pick 只在 ok 时可选，ambiguous 检查 candidates。OS Mech 用原始 DESIGN 和 PACKET 执行 os-mech pick DESIGN PACKET --triangle I --weights A B C，非空 instance 加 --instance，关节按原 positions 重现。工程计量交给 CAD。


## 批量、动画与恢复

- 按顺序执行 timeline 数组，每步给 time（秒）、camera 和可选 patch。patch 累积。用 scene.json 和 frame.json 重放。共享表和增量快照须连同父目录保存。python -m examples.motion 生成 36 帧关节、分解与相机绕行示例，GIF 为 80 ms 每帧，姿态时间取 1/12 秒。普通帧请单独 snapshot。材质 texture 是本地 sRGB 文件路径，显式网格 uv 每顶点一对，左下原点、重复、最近邻，仅工程模式。外部文件需保持不变。
- 以第一次返回的正交 camera 和原 size 再请求 region=[左,上,右,下]、scale=4，直接重算区域的高清几何数据。axes=true 添加方向标。尺寸和方向只写显示 PNG。pick 命中三角边时可在目标内部偏移几个像素再查，核对 id，不能把新像素当成原像素。
- 颜色、深度和面号依据中心光线，studio 的显示 RGB 和 linear 来自独立路径采样，机器数组仍是直射几何。透明合成按交点逐层计算，前后表面各算一次。共边可能有重复交点。封口面号与三角号为 -1，权重 NaN。工作目录中 .incomplete 标志表示写入中断，应从最近快照重算。请为每帧指定独立目录，不并发写同一路径。
- 参阅 [技术方案和复测](REPORT.md)、[光学边界](OPTICS.md)、[采样参数](STUDIO.md)。异常请求回滚进程内状态，不撤销已输出文件。serve 适合单写者和可信路径，无鉴权与沙箱。
