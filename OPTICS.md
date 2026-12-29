# OS Optics 适配与证据边界

输入来自 [OS Optics 13cd05a](https://github.com/JunLin615/os-optics/tree/13cd05a288dc2f24bc07ede6ea9995d9d8eeac6f) 的公开 project run 工件 optical_scene.json，版本 3.0。仓库保留本次运行导出的 42 KB 示例 [optical_scene.json](examples/optical_scene.json)，不需要安装 OS Optics 就能重建设计视图。

```powershell
python -m examples.optical examples/optical_scene.json out
```

生成 out/section.json（建议 1440 × 800）和 out/product.json（建议 1280 × 800）。通用入口为 os_render.optics.adapt(scene, rays=True, radius=.035)，接收已解码字典。光线显示半径单位 mm，主光线加倍。examples.optical.assembly 的镜筒仅适用于本案例。

## 重做追迹

在另行安装 os-optics==0.19.0 的隔离环境、仓库根目录下运行以下命令，使用空的追迹输出目录。

```powershell
os-optics project example --kind beam_expander > base.json
python examples/fields.py base.json fields.json
os-optics project run fields.json --out-dir traced
os-optics project verify traced
python -m examples.optical traced/optical_scene.json out
```

fields.py 将公开扩束示例改成短间距的三束演示，移除原有扩束目标。此次执行状态 COMPLETED，没有声明性能指标。三个平行入射源在 Z 方向的偏移依次为 −2.9、0、+2.9 mm，波长为 465、532、635 nm。每束追迹 96 条瞳孔光线，视图只取引擎导出的 12 条及一条主光线，省略延长线。可按 source.engine_run.trace_hash、source.project 和原始输入核对。每条管线保留原始路径 ID、波长、点列和路径总末端功率 final_power_W，不能把复制的路径功率按射线累加。颜色来自 display_rgb，仅作显示，不能据此推算辐照度。

## 几何范围

只接受设计坐标系、毫米、两面单片正平凸透镜（局部 +Z 从球面到平面），跳过光源占位符。按曲率半径和顶点建立矢高，沿外缘半径离散，四元数 wxyz 将局部坐标旋转至世界坐标。材料采用 display_media 标称折射率，忽略色散、镀膜和衍射。原始曲面、通光口径、观测平面及其孔径保留为来源信息。未建模其他透镜、自由曲面、镜面或传感器。更多类型至少需要有单位的局部矢高函数或三角网、局部至世界变换和有效口径。

镜筒、压圈、金属色和中间半径 3.7 mm 的光阑均为展示设计，未参与追迹，不能用于干涉或渐晕判断。剖面只保留壳体 Y ≥ 0 的一半并封口，保留完整透镜与全部导出光线路径。产品图隐去光线并使用完整壳体。可移除 os_render/optics.py 和这些光学示例，核心无反向导入。
