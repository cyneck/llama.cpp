# 进度

* R0 仅新增文档和环境清单，核对上游路径和参数。未安装 CMake、CUDA 或模型。自动审批因 AGENTS.md 逐次确认规则拒绝文档提交，保留未提交补丁。
* R1 bench.py、fake.py。Linux 模拟 CLI 运行两组六配置，6/6 token 比较通过，改动占位文件曾触发哈希不兼容。无真实模型、Windows、驱动、显存或延迟结论。下一步运行 A/B/C 并检查计数器支持。
* R2 replay.py、test_lab.py。4 项 unittest 通过。合成 MCT1 单槽 32 字节，序列 1 1 1 2 3 4 1 1，两策略均 3 hit 5 miss，LRU 上传 160 字节，原型上传 32 字节并转 CPU 4 次。仅为逻辑验证。budget 仅计算容量，尚未接入运行时。下一步实测校准、按层分组和跟踪 KV 增长。
* 各轮均可切回 q4-base 工作树。未改推理路径、未触发外部 CI。后续提交按 docs、bench+fake、replay+test 分开审核。

## P1 增量

* R3 安装项目本地 CMake 3.31.6，Debug CPU 构建 libllama.so 成功，确认产物包含 q4_stats_v1。修改 src/llama-moe-cache.cpp 并新增 q4-observe.h。未动 CUDA 或调度。native.sh 对照 4096 条记录的 hit、上传数、CPU 数，0、1、invalid 三种开关分别通过。模拟服务全六组一致，强制 graph 的负例六组全部正确拒绝。10 个 Python 单测通过。真实服务尚未运行。
* R4 cpu_trace.cpp 首次未加载测试模型的 MTP 层导致上游 loader 断言。按上游 fixture 改用 load_mtp=true、llama_process 后，CPU 模型连续 64 步成功，采集四层 256 条实际路由。使用模拟布局的 MCT1 经 sweep.py 回放，0/4/16/80 MiB × 0/0.5 共八组。share=0 时 4 和 16 MiB 各为 2239488 与 1764864 模拟上传字节/token。只描述该随机 DeepSeek2 测试模型的回放，无物理传输或提速结论。
* R5 calibrate.py 复用上游拟合，advise.py 加入预算窗口和模型布局验证。六组人工校准数据经 CLI 成功，三个人工窗口返回 0/0/2304 MiB 上限。没有实机校准。只建议下一次新建上下文，运行中不改槽位。
* 下一步在 24 GiB 单卡按 P1.md 先做 Off/Graph/Host 输出与统计核对，再用原生 MCT1 做独立会话校准与留出测试。重点确认锁页、重复上下文、CPU share、借用和服务退出行为。各轮回退见 P1.md。
* 上游 test-moe-cache-ops 已构建并执行。CPU 注册成功，动态探测另提示 libggml-cpu.so 缺少 ggml_backend_init。全部 24 项不支持，0 passed、0 failed，不计通过。见 evidence/upstream.txt。

## P2 主机成本选择

* R6 新增 src/q4-cost.h 和主机回调开关，P1 CPU 重编链接通过，未修改 CUDA。4 个回退和 5 个非法输入检查、10 个 Python 单测通过。上游 GPU 项 24 个不支持。
* R7 真实随机模型 CPU 前向路由与 P1 相同。两组价格各九例的独立 C++/Python 规划计数一致。53 槽样本上传增加，重复 ID 反例估算延时上升。禁止由模拟推断加速。
* R8 diagnose.py 模拟服务全六组、反序两组流程通过。下一步需真实 Windows/Linux 24 GiB NVIDIA、量化文件及预算校准。未提交、未推送。回退与门槛见 P2.md。

## P3–P6 SATA 分支实验

* P3 单文件索引、4 KiB 对齐、Q4_0/F32 精确切片及短读检查。下一步核对实机 GGUF 的布局与容量。
* P4 两级关联树、训练留出切分和无置信结果回退。随机前向无规则，构造样本 12/16 命中。下一步采集独立 Qwen4 会话。
* P5 沿用设备/主机有效槽检查和同步所有权，新增文件后端回放与容量检查。留出样本 4/17/107 分别由一级、二级、文件服务。下一步确认真实盘未命中率。
* P6 聚簇副本、校验后冷填充、异步有界预取。CPU 构建成功，16 项 Python 测试、96 与 768 段原生副本测试通过。24 项上游设备测试未支持。实机 A/B 和回滚见 SATA.md。未提交、未推送。
