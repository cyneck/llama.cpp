# 单卡 Qwen4 Decode 专项
> 更新：P1 已增加 src 下的可选统计。请先读 P1.md，再按本文了解初始设计。

目标是在 24 GiB 独显上保持输出一致、历史完整、无 OOM，降低交互尾延迟。environment.txt 锁定浅克隆的上游版本，以完整 SHA 为准。独立本地分支 dev/q4-working-set，未发布。补丁只新增 q4lab。原工作区用 git worktree add --detach ../clean-q4 q4-base 获得干净基线。已应用补丁且未编辑时可用 git apply -R --check q4lab.patch 再 git apply -R q4lab.patch。

## 需求和源码审计

[官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的 35B 主干外另有约 20B N-gram 和 2B MTP。40 层中 30 Gated DeltaNet、10 Qwen Sparse Attention，256 选 8 加共享 1。到机核实 GGUF 的实际张量类型、MTP 是否打包、加载大小。不能按 35B × 半字节估算。

* conversion/qwen4exp.py 映射 Qwen4Moe 到 qwen4exp。src/models/qwen4exp.cpp 校验 PLE 元数据和行数，按需读表，主机算行号并可预取，支持另带 scale 的 FP8 表。src/llama-arch.cpp 把 per_layer_token_embd 归为输入层 GET_ROWS。显式绑定表到 CPU，实机仍须核对日志及 gather 所在设备。
* docs/moe-cache.md 和 src/llama-moe-cache.cpp 已有分组 LRU、CPU share、CUDA 小批图内 lookup、分阶段执行、主机缓存和直接读盘、计算缓冲借用。填满前 miss 可直接上传。ubatch 阈值不能简单等同 prefill/decode。
* scripts/moe-cache-tune.py 已有两档容量三档 share 拟合与 MCT1 回放。LLAMA_MOE_CACHE_TRACE 关闭图内 lookup，单独采样，不纳入主性能比较。

## 计划与门槛

1. P0 锁版本，验证采集和正确性。实机按实验手册运行，若 token 不一致，暂停提速结论并复查 logits 和路由。禁止修改 router、跳过专家或丢弃 KV。
2. P1 可观测性。先复用析构统计，再加分段采样。区分 CPU 服务、排队、GPU、异步上传与重叠等待，使用独立校准集和留出会话核对排序。
3. P2 离线比较冷热准入与 LRU。当前原型以历史计数作复用代理，每 256 个记录减半。仅当估计复用收益覆盖上传且不挤走更热专家才准入。单设备等尺寸全局槽，记录内去重，串行成本，不复刻上游分组、在途保护或重叠。不得据此推断加速。
4. P3 从显存上限扣除固定权重、KV、递归状态、计算峰值和余量，按完整槽分配。按实际已分配字节计，不重复扣借用空间。只在同步边界缩容，排空在途引用，扩容需连续空闲窗口。容量不足回退 CPU 或拒绝新请求。以相同工作量 P95 改善且无正确性回退作为接入门槛。
