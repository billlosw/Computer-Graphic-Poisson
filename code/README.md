# 泊松图像编辑

在仓库根目录初始化 Git 子模块，再进入 `code/`。父仓库锁定 OpenCV 4.10.0 和 Eigen 3.4.0 的具体提交。切换父仓库版本后再次执行子模块更新命令。

```sh
git submodule update --init --recursive
git submodule status
cd code
```

使用 C++17 和 CMake 3.20 以上。`third_party/eigen` 提供头文件，CMake 从 `third_party/opencv` 静态编译 core、imgcodecs、imgproc。首次编译耗时较长，后续使用同一构建目录增量编译。运行时无需设置 OpenCV DLL 路径。

## Windows x64

本机使用 Visual Studio 2022 Build Tools 的 MSVC 19.44。在 Developer PowerShell 中运行，确保 CMake 和 CTest 在 PATH 中。

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel 5
ctest --test-dir build -C Release --output-on-failure
./build/Release/poisson_fusion.exe --help
```

实验环境通过 `python -m venv .venv` 和 `./.venv/Scripts/python.exe -m pip install numpy pandas matplotlib` 创建。使用 `./.venv/Scripts/python.exe` 运行脚本。

## Linux

在单配置生成器下使用以下命令。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/poisson_fusion --help
```

## 运行样例

以下命令在 `code/` 下运行。克隆使用 `source target mask output mode`，模式 0 为普通克隆，模式 1 为混合梯度。选区编辑使用 `edit operation bg mask output`，输出目录需事先存在。

```powershell
$exe = "./build/Release/poisson_fusion.exe"
& $exe ../01_seamless_cloning/fg.png ../01_seamless_cloning/bg.png ../01_seamless_cloning/mask.png 01.png 0
& $exe edit flatten ../03_texture_flattening/bg.png ../03_texture_flattening/mask.png 03.png
& $exe edit illuminate ../04_illumination/bg.png ../04_illumination/mask.png 04.png
& $exe edit tile ../05_seamless_tiling/bg.png ../05_seamless_tiling/mask.png 05.png
& $exe edit decolor ../06_color_editing/bg.png ../06_color_editing/mask.png 06_A.png
& $exe edit recolor ../06_color_editing/bg.png ../06_color_editing/mask.png 06_B.png
./.venv/Scripts/python.exe experiments/run_examples.py --exe $exe --cases all
```

`flatten` 以灰度低于 100 的选区像素标记笔画。`illuminate` 在对数亮度上求解，按新旧亮度比恢复 RGB。`tile` 适用于已滚移半周期、接缝位于中央十字的纹理。`decolor` 使用灰度背景，`recolor` 以 RGB 系数 (1.5, 0.5, 0.5) 构造源图。

脚本将 PNG、局部对照和 2×2 平铺图保存在 `results/images/`。`results/metrics/examples/` 包含命令、裁剪框、计时和残差。04 的 JSON 记录选区亮度分位数和至少一个通道达到 255 的像素比例。05 的 JSON 记录中央切口和跨块边界处相邻像素的 RGB 平均绝对差分。

## 迭代求解

默认求解器是 `ldlt`。普通克隆、混合梯度和选区编辑都可追加 `--solver gs` 或 `--solver cg`。以下命令记录样例 02 的 CG 收敛过程。

```powershell
& $exe ../02_mixed_gradients/fg.png ../02_mixed_gradients/bg.png ../02_mixed_gradients/mask.png 02_cg.png 1 --solver cg --rtol 1e-6 --atol 1e-10 --max-iter 10000 --metrics cg.csv --history cg_history.csv
```

示例使用默认阈值和轮数上限。每个通道以目标图选区内的值为初值，真实残差满足 $\|b-Ax\|_2\leq\max(\mathrm{atol},\mathrm{rtol}\|b\|_2)$ 时收敛。右端全零时相对残差列留空。任一通道达到上限仍未收敛时，程序返回非零状态，保留诊断数据并跳过图像写入。

`cg.csv` 记录配置和各阶段耗时，`cg.csv.channels.csv` 记录各通道的初始残差、最终残差与停止原因。`cg_history.csv` 从第 0 轮开始记录真实残差，时间为各通道自求解开始累计的毫秒数。性能计时实验省略 `--history`，避免 CG 每轮额外计算真实残差。

### 预条件共轭梯度

`pcg-ssor` 和 `pcg-icc` 共用 CG 迭代过程。前者通过前代和回代应用 SSOR，松弛因子 `--omega` 默认为 1，取值严格在 0 和 2 之间。后者使用 Eigen 的 `IncompleteCholesky`。同一张图的三个通道共用一次预处理。

```powershell
& $exe ../02_mixed_gradients/fg.png ../02_mixed_gradients/bg.png ../02_mixed_gradients/mask.png 02_ssor.png 1 --solver pcg-ssor --omega 1.5 --metrics ssor.csv
& $exe ../02_mixed_gradients/fg.png ../02_mixed_gradients/bg.png ../02_mixed_gradients/mask.png 02_icc.png 1 --solver pcg-icc --metrics icc.csv
```

比较求解耗时时，对每次运行先将 `setup_ms` 和 `solve_ms` 相加，再取重复运行的中位数。前者包含 SSOR 对角提取或 ICC 分解，后者包含每轮预条件操作。`total_ms` 还包括引导场、编号、装配和结果写回。

### 多重网格

```powershell
& $exe edit tile ../05_seamless_tiling/bg.png ../05_seamless_tiling/mask.png 05_mg.png --solver mg --levels 10 --smooth 2 --metrics mg.csv --history mg_history.csv
```

`--levels` 限制总层数，包含最细层。`--smooth` 指定每个 V-cycle 在各非最粗层上分别做几次前向和反向 Gauss–Seidel 扫描。两项均取正整数，示例使用默认值。

每粗化一次，原图上的网格间距加倍。双线性插值只使用在当前单元内沿选区四邻域可达的粗点，剩余权重归一化。没有可用粗点时，把该像素提升为独立粗点。用延拓矩阵 $P$ 构造粗层矩阵 $P^TAP$，把残差 $b-Ax$ 限制到粗层求解误差，再延拓回细层修正当前解。各通道共用网格层次和最粗层的 LDLT 分解，建层和分解耗时计入 `setup_ms`。

`mg.csv.levels.csv` 从第 0 层开始记录未知量数、非零元数、粗点总数和其中的提升点数。未知量数降至 256 及以下、达到层数上限或粗化后规模未减小时，分别记为 `coarse_limit`、`level_limit`、`no_reduction`。`mg.csv` 的 `actual_levels` 记录实际层数。只有一层时，`method` 为 `single_level_ldlt`，通道表的迭代次数留空。多层时每轮对应一次 V-cycle。
