# P3–P6 单卡 SATA 实验

上游 43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100。源码包已含全部变更，勿重复打补丁。干净上游选 q4-SATA-full.patch，未改动的 P2 选 q4-SATA-from-P2.patch。应用前 git apply --check 文件名，应用用 git apply 文件名。撤销先 git apply -R --check 文件名，再 git apply -R 文件名并重编。工作区没有提交或推送。

## 实现

* P3 通过仓库自带 gguf-py 扫描单文件 GGUF 的 ffn_gate、up、down 或 gate_up 专家张量。按 3D 张量的最后一维切分，输出按层和原专家 ID 寻址的 index.json。每段为文件字节起点和长度，页号为起点整除 4096，页内偏移为余数。4 KiB 是副本布局粒度。运行时只接受源文件映射内的连续主机权重。额外的 scale、共享专家、PLE、KV 仍走原实现。
* P4 读取可信上游 MCT1 单 token 记录，按最低层重现位置分出前 75% 训练、其余留测。构建层 → 当前专家 → 下一连续层候选的两级关联索引。至少观察四次，目标出现比例至少 75%，每个当前专家保留一个目标。推理取最高置信候选，同分取输入先出现者。只用于预取。无规则时不生成 plan.txt。训练请用单路同模型数据，过滤大批记录可能跨请求，独立会话验证不可省略。
* P5 保留上游设备缓存、主机有效位与借用逻辑。在 src/llama-moe-cache.cpp 的主机 lookup 之后检查下一层 GPU/主机驻留，跳过已驻留专家；对借用槽保守处理。只为单设备、单 token、显式 host lookup、未钉住的 mmap 区启用提示，排除原生 trace 和直接 I/O。异步线程不写缓存槽。Python 回放使用两个有界按字节 LRU 和实际磁盘文件，模拟 GPU 与 RAM，另有单个预取任务及临时合并缓冲。不同于上游 CRF 的替换策略。
* P6 按训练集共同入选频率贪心排列同层专家。副本 cluster.bin 各专家起点 4096 对齐，关联 .map 记录源和副本切片偏移。原 GGUF 保留且必须同时存在。C++ 在启动时逐段对照活动张量，失败则禁用副本。仅在已有主机层冷填充时向上游拥有的槽复制，GPU 异步上传仍使用原槽。LLAMA_Q4_SATA_STORE 是副本路径，LLAMA_Q4_SATA_PLAN 是计划路径，可独立启用。预取优先使用校验后的副本范围，通过工作线程调用上游 llama_prefetch（Linux MADV_WILLNEED，Windows 依赖构建及系统支持）。最多一个任务，忙即丢弃，每候选 1 MiB、每轮层号回绕 4 MiB 的逻辑提示上限，实际页取整与系统预读可更大。退出时等待线程再释放映射。Python 回放将相邻且已被请求的区间合并到最多 1 MiB，逻辑合并次数不代表运行时物理 SATA 请求数。

## 实机步骤

单卡 V100 PCIe 32 GiB、64 GiB RAM、20 核、SATA SSD。假设有效顺序读取 400 MB/s，20 token/s 时整段 50 ms 最多读 20 MB，若磁盘仅分配 15 ms 则为 6 MB/token，随机读会更低。不要把假设当测量。先看真实盘和内存是否已缓存整个模型。若全驻留或无冷未命中，无需副本。

使用支持 Volta sm_70 的 CUDA 工具链，在源码根用 cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release 和 cmake --build build --config Release --target llama-server test-moe-cache-ops -j 4。检查 test-moe-cache-ops 输出，跳过不能算通过。Python 3.10+，GGUF 读写需要 NumPy 和仓库 gguf-py 依赖，本轮 NumPy 2.3.5。准备两个内容不同的 UTF-8 文件 train.txt、held.txt；脚本重复或截取至每路窗口减 128 token。以下参数是小规模冒烟起点，4096 MiB 设备缓存和 4096 MiB 主机层，沿用六线程以控制变量。

Linux
```sh
S=build/bin/llama-server
M=/models/q4.gguf
python3 q4lab/bench.py "$S" "$M" T --sata --quick --mib 4096 --trace --rounds 1 --prompt-file train.txt
python3 q4lab/sata.py T/4096-1/route.bin Plan --model "$M"
python3 q4lab/bench.py "$S" "$M" A --sata --quick --mib 4096 --prompt-file held.txt
python3 q4lab/bench.py "$S" "$M" B --sata --quick --mib 4096 --prompt-file held.txt --compare A --sata-plan Plan/plan.txt
```

Windows PowerShell
```powershell
$S="build/bin/Release/llama-server.exe"
$M="D:/models/q4.gguf"
py -3 q4lab/bench.py $S $M T --sata --quick --mib 4096 --trace --rounds 1 --prompt-file train.txt
py -3 q4lab/sata.py T/4096-1/route.bin Plan --model $M
py -3 q4lab/bench.py $S $M A --sata --quick --mib 4096 --prompt-file held.txt
py -3 q4lab/bench.py $S $M B --sata --quick --mib 4096 --prompt-file held.txt --compare A --sata-plan Plan/plan.txt
```

如果 Plan/report.json 没有规则，跳过 B。若有足够额外磁盘空间且希望测试副本，以下命令在 Linux 执行；PowerShell 用 py -3 替换 python3。目录必须全新。副本需要约等于所有路由专家权重的空间，还要预留页对齐和元数据。打包会完整写入并复核；启动会重新校验全部绑定权重，SATA 上可能很慢且会预热文件缓存，服务启动等待上限 900 秒。运行时须保证原文件、副本和索引不被改写或截断。

```sh
python3 q4lab/sata.py T/4096-1/route.bin Packed --model "$M" --pack
python3 q4lab/bench.py "$S" "$M" C --sata --quick --mib 4096 --prompt-file held.txt --compare A --sata-store Packed/cluster.bin
python3 q4lab/bench.py "$S" "$M" D --sata --quick --mib 4096 --prompt-file held.txt --compare A --sata-store Packed/cluster.bin --sata-plan Plan/plan.txt
```

无规则也可单测 C。无冷填充或零提示的实验臂会报未激活。去掉 --quick 扩展至 4K/32K/128K × 单双路，比较组保持相同轮数和输入，换新目录。--sata 固定 -lm mmap、CPU share 0、主机查找和直接 I/O 关闭。另跑 P1 默认图内及上游自动 I/O 对照。测试结束不传 --sata、--sata-plan、--sata-store；直接使用 server 时清除上述两个路径变量及 LLAMA_MOE_CACHE_IN_GRAPH、LLAMA_MOE_CACHE_DIRECT_IO 后重启即可回退。只清理自己创建的实验目录。

记录各 result.json 的 token 一致性、峰值内存、TTFT、TPOT P95、吞吐、storage、sata 和 store。issued 仅表示调用提示函数；copied 是副本到主机槽的字节，均不等于物理 I/O。Linux 用独占盘 iostat -dx 1，Windows 用性能监视器的 PhysicalDisk 读字节、操作数和时延，区分启动校验、冷运行与稳态。未实际验证 Windows。建议独立 A/B 和 B/A 各三轮、正式 30 请求以上。要求无截断、无输出差异、无 OOM，实测稳态单路 ≥20 token/s、平均 TPOT ≤50ms，P95 改善至少 5% 且盘读取量增幅不超过 5%，启动开销另报。尚未满足这些放行条件。

## CPU 复现及结果

按 P1.md 编译 CPU 后从根目录运行
```sh
python3 -m unittest discover -s q4lab -v
sh q4lab/sata_check.sh ../cpu ../sata-run
sh q4lab/cpu_trace.sh ../cpu
python3 q4lab/sata_forward.py ../layout.gguf
python3 q4lab/sata.py ../cpu/cpu.trace ../replay --model ../layout.gguf --pack --replay --gpu-mib 4 --ram-mib 16
../cpu/store-test ../layout.gguf ../replay/cluster.bin
```

回放在 CPU 内存中保存真实字节，建议先用小预算；--replay 默认 20 GiB 和 32 GiB，不宜直接用于内存紧张的机器。所有实验仅读取可信文件。测试夹具 GGUF 只有权重布局，不可用于生成文本。交付包 sata-proof 中含数据和日志。

* CPU 模型实际前向 256 条路由与 P2 一致。随机 DeepSeek2 权重路径、人工匹配形状的 F32 文件。192 条训练产生零条合格规则。64 条留出记录共 128 次专家请求，模拟一级命中 4、二级命中 17。逻辑读取 321 → 92，31,555,584 字节不变。不是实际盘吞吐数据。
* 可预测再换相的合成夹具产生 16 条规则，留出 16 次预测命中 12。缓存过滤后发出 13 次，实际用上 12 次，浪费 196,608 字节。无提示普通布局、无提示聚簇、带提示聚簇的逻辑读取各 192、32、45 次。所有回放内容摘要一致。
* C++ 读入计划，真实 mmap 与异步提示压力测试、关闭回收及副本复制负例通过。上游 GPU 测试在 CPU 全跳过，模拟服务只验证命令行和日志，不证明真实 GPU 缓存正确性或速度。
