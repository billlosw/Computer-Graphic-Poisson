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
