# OS Render 0.3 · Agent 调用入口

可信本机，纯无头。无需显示器、网络、CAD 引擎或模型服务。输出路径由调用进程分配。跨进程复用先确定同一版本、同一个本地场景库和一个独立队列目录。

## 启动并确认实际后端

### 直接运行完整离线包

先用来自可信渠道的完整 SHA-256 校验 ZIP。CPython 3.12 x64 在 Windows 或 Linux 上可直接执行已核对的 ZIP。只会临时解出本平台安装所需文件。也可读取 ZIP 内 `START.json` 的 `direct_argv`，将占位符替换为绝对路径。调用方提供独立的 `--env` 根目录，多个进程可以共享它。

~~~text
python -I -B -S os-render-0.3.3-offline.zip --device cpu --plan
python -I -B -S os-render-0.3.3-offline.zip --device auto --env ./runtime
~~~

持有独立可信的脚本与摘要时，可先在脚本内校验整包，再选择归档。这里的 HEX 表示预先取得的 64 位十六进制摘要。

~~~text
python -I -B -S provision.py --kit os-render-0.3.3-offline.zip --kit-sha256 HEX --device cuda --env ./runtime
~~~

直接执行 ZIP 时，Python 先载入包内入口，入口参数不能代替外部信任校验。程序始终核对发行索引、所选 ZIP、轮包清单、轮包和实际安装文件。`kit.outer_verified` 表示本次命令是否另外用传入的 SHA-256 校验了整个外层 ZIP。`--plan` 校验安装材料，不创建运行环境。程序仅在退出码为零且 `status=ready` 后，将 `install.command` 数组原样作为后续命令前缀。要求 GPU 时指定 `--device cuda`，允许回退时检查 `checks` 和 `distribution.fallback`。

### 免安装和单平台包

Windows 免安装目录内用 `python.exe -B -m os_render`。标准安装用 `os-render`。离线轮包在 Windows 或 Linux x64 上使用匹配的 CPython 3.12 执行以下步骤。目录需有 `bootstrap.py`、`bundle.json` 和对应 wheel。

~~~text
python -I -B -S bootstrap.py --layout unpack --device cpu --plan
python -I -B -S bootstrap.py --layout unpack --device cpu --env ./runtime
~~~

`--device cuda` 自动选择 Studio 组件并要求真机探针通过。允许回退用 `--studio --device auto`。省略 Studio 只安装工程核心。返回 `status=ready` 后取 `install.command` 数组，在末尾追加参数，用 `subprocess.run(argv, shell=False)`。不要解析或自行拼接脚本路径。重复安装会验证记录和依赖，返回 `created`、`reused` 或 `repaired`。并发安装共享同一个专用目录，`--repair` 强制创建新副本。`unpack` 不依赖 pip、venv、ensurepip。默认 `--layout venv` 需要后两者，适合从独立解释器导入 Python API。安装前从可信来源对照分发清单，内容校验不能证明来源。

~~~text
os-render capabilities
os-render capabilities scene
os-render doctor --device cpu
os-render devices
os-render doctor --device cuda
~~~

`capabilities` 返回可用主题。`capabilities TOPIC` 的 `entry` 是追加参数，`requests` 可逐行原样发到对应进程，依次读取一行 JSON。不同任务使用新的工作目录。`devices` 仅列可探测的显卡，`doctor` 会渲染并验证数值，CUDA 还须检查 `checks.cuda.verified` 和 `checks.studio_cuda.verified`。诊断只取 stdout，原生后端日志走 stderr。没有 GPU 或只装了核心，可直接跑 CPU 任务。

### Windows 原生依赖与安装恢复

0.3.1 在 Windows 上首次加载 Dr.Jit 时检查原生临时目录。中文路径优先使用同一目录的短路径，禁用短文件名时还会检查 `TEMP` 和 `TMPDIR`。启动时可为子进程显式设置 `OS_RENDER_JIT_DIR`，使用可信的已有、可写、简短的 ASCII 绝对路径。只在导入时临时替换当前进程的 `TMP`。进程外和系统设置保持原样。检查 `doctor.native_temp`，若收到 `NATIVE_TEMP_PATH`，换可用目录后重发。Python 直接访问 Dr.Jit 使用 `os_render.drjit_backend()`。绑定 GPU 时把原生依赖的导入留在子进程，工作池父进程应避免预先加载。

`unpack` 的 `pending-*.json` 只记解包位置，禁止从中直接取启动命令。重发同一请求会重新核对全部 wheel 记录并再跑探针，成功后才产生就绪记录。已通过内容校验的目录遇到设备自检失败时不会因为设备问题反复解包。使用 `provision.py` 的默认 `auto`、`unpack` 时，无法提供兼容的原生临时目录会自动改用 CPU 核心并记录 `distribution.fallback`。显式指定 CUDA 或 Studio 时保留错误。详细约定见 [兼容性回归](ACCEPTANCE-0.3.1.md)。

## 长任务与多进程

安装返回 `install.command` 后，附加以下参数即可执行带故障接管的任务。将 `ROOT` 换成所有客户端共享的绝对本地队列目录，`REQUEST.json` 换成包含场景的请求文件。

~~~text
queue run ROOT REQUEST.json --agent observer --retries 2
~~~

相对输入路径从请求或场景的位置解析。程序接管请求里的输出和检查点位置，退出码为 0 且 `status=done` 时读取回复中的 `out`。用同一个命令复用结果。并行运行的客户端应选同一版本和同一队列。详见 [文件提交与 GPU 协调](DURABLE.md)。

## 从未知场景到证据

启动 `os-render serve`，下面每行一个请求。也可用 Python 的 `Session.request(dict)`。右手毫米制。JSON 文件、OS Mech 原始观察包或内联对象都可作为 scene。

~~~jsonl
{"op":"validate","scene":{"objects":[{"id":"plate","box":[8,6,1]},{"id":"post","height":2,"radius":1,"translate":[2,0,1.5]}]}}
{"op":"scan","size":[192,128],"targets":["plate","post"],"device":"auto","views":[{"view":"top"},{"view":"side"},{"view":"iso"}],"max_views":2,"out":"scan"}
{"op":"render","out":"a","outputs":["rgb","object","depth"],"storage":"npy","size":[160,128],"camera":{"eye":[0,0,18],"target":[0,0,0],"up":[0,1,0],"span":8,"perspective":false}}
{"op":"pick","out":"a","pixel":[117,65]}
{"op":"render","out":"b","outputs":["rgb","object","depth"],"storage":"npy","size":[160,128],"camera":{"eye":[0,0,18],"target":[0,0,0],"up":[0,1,0],"span":8,"perspective":false},"patch":{"post":{"translate":[-2,0,1.5]}}}
{"op":"compare","before":"a","after":"b","out":"delta"}
{"op":"unload"}
~~~

- `validate` 成功后保留场景。快速查看已知或未知目标用 `scan`，不指定 targets 则找屏幕覆盖大的实例。目标被遮挡时用 `observe`，检查 natural、cut、isolate 类型。多层遮挡用 `query`。相机重构、选点和数据集见 [OBSERVE.md](OBSERVE.md)。
- 只消费 `status=ok` 的选点。`ambiguous` 保留候选，可用同一目标内部的另一像素复核。`miss` 不代表对象不存在。原始选点不可用新点替换。工程计量回到 CAD。`pick.out` 指既有帧，轻量帧需匹配的场景。批量改用 `pixels`，需要写证据时另给 `report_dir`。
- 版本比较用前帧返回的完整 `camera` 和 `size` 锁定。只传同一个 view 名称会重新构图。`object` 是帧内序号，跨帧按实例 id 对照。数组索引为 `[y,x]`，像素中心从左上 `[0,0]` 起。bbox 的右、下边界不包含在内。
- 请求失败检查 `code`、`message`、`retryable`、`action`。`CONTEXT_LIMIT` 给报告目录或调整 `context_bytes`，`STALE_FRAME` 装回原始修订，`GPU_OUTPUTS` 改为受支持通道或 CPU。遇到 `.incomplete` 或 `.incomplete-render` 不消费该帧或批次。`serve` 出错后可继续发送请求。

## 多调用方共同完成一项工作

一个进程运行 `os-render queue client queue`。不同进程使用同一绝对队列路径，每行提交以下控制消息。允许多个进程同时发相同请求，agent 填各自标识。

~~~jsonl
{"op":"apply","agent":"worker-A","request":{"scene":{"objects":[{"id":"block","box":[4,3,2]}]},"size":[240,160],"outputs":["rgb","object","depth"],"device":"auto","memory_mb":512},"broker":{"workers":2,"memory_mb":2048}}
~~~

`apply` 自行选出本地调度进程、等待并校验成品。只有顶层 `status=done` 才可读 `out`，该目录只读。原样重发可复用结果或接手中断工作。多个独立请求可用 `apply_many` 加 `requests` 数组，队列满时协助处理积压任务。也可用 `submit_many` 后接 `drive`。`wait` 只等待。需要长时间复用热进程时由一个监督进程运行 `queue broker ROOT`。支持显式 `gpu_indices` 和 `worker_limit_mb`。详见 [DURABLE.md](DURABLE.md)。

大场景先 `publish` 到 [场景库](STORE.md)，后续只传返回的 `scene` 句柄。重复计算先 `prepare` 加 `spatial=true`。建议 `object_table=auto`、`storage=npy`。使用 `estimate` 预估资源，显式给 `memory_mb`、`timeout` 和 `max_pixels`。更细的功能入口在 [README.md](README.md)。
