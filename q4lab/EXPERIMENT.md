# 实机实验

从仓库根目录执行。Python 3.10+ 标准库，NVIDIA 驱动、CUDA 工具链、CMake 和 C++ 编译器。独占物理 GPU 0，使用同一单文件 4-bit GGUF，确保主存、磁盘和散热充足。先清理自定义 LLAMA_ARG 和缓存环境变量，记录电源、CPU、RAM 和量化说明。结果目录必须是新目录。

Linux
```sh
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-server -j 4
python3 q4lab/bench.py build/bin/llama-server /models/q4.gguf A
python3 q4lab/bench.py build/bin/llama-server /models/q4.gguf B --mib 4096 --compare A
python3 q4lab/bench.py build/bin/llama-server /models/q4.gguf C --mib 4096 --share 0.5 --compare A
```
Windows PowerShell（Visual Studio 多配置）
```powershell
cmake -S . -B build -DGGML_CUDA=ON
cmake --build build --config Release --target llama-server -j 4
$server = "build/bin/Release/llama-server.exe"
py -3 q4lab/bench.py $server D:/models/q4.gguf A
py -3 q4lab/bench.py $server D:/models/q4.gguf B --mib 4096 --compare A
py -3 q4lab/bench.py $server D:/models/q4.gguf C --mib 4096 --share 0.5 --compare A
```

每路 4096/32768/131072，单路和双路，每组重启。总上下文乘路数，关闭 fit，4096 MiB 为试验值，无适配承诺。每路重复固定英文句子的 token 至窗口减 128，贪心 seed 42，生成 64，禁 prompt 缓存。检查 server.log 实际 placement、KV、缓存容量和 timings 的 prompt 数，超限记失败。每组预热一次，正式默认 5 次，报告前用 --rounds 30，轮换顺序。重复输入压力测试须另补自然会话。

result.json 保存参数、模型和程序哈希、token 序列，match 比较全部正式输出。手动确认服务版本和非实验参数一致。TTFT 从发请求到首个含 token 的 SSE，TPOT 为首末 token 间隔除 63，P95 按请求最近秩，合包影响时间。decode_tps 不含首 token，total_tps 包含 prefill。cache 为进程累计含预热，上传字节从 MiB 反算。samples 为单调秒、设备已用 MiB、PCIe RX/TX KB/s，约 200ms 加命令耗时，进程启动至末轮的梯形积分仅为整卡估计，峰值可能漏采。驱动不支持时退回仅显存，缺失为 null，需另用 Nsight 核对。退出异常或日志缺失不得当作零。

另复制 B 命令改目录为 T，去掉 --compare A，加 --trace --rounds 1。使用实际校准微秒数替换以下示范值，槽数按相同有效载荷预算计算。
```sh
python3 q4lab/replay.py T/4096-1/route.bin 512 --cpu 10 --upload 12 --gpu 2
```
Windows 用 py -3。仅处理可信 MCT1 文件。CPU 测试从 q4lab 目录运行 python3 -m unittest -v。Linux 模拟入口如下，fake.py 同时充当模型哈希占位文件。
```sh
python3 bench.py ./fake.py fake.py mockA --rounds 1
python3 bench.py ./fake.py fake.py mockB --mib 1024 --compare mockA --rounds 1
```
