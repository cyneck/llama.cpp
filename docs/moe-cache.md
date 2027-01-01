# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-host-mib N` | host RAM tier in MiB between the cache and the model files, split among the GPUs like the cache (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-profile PATH` | load expert heat at startup and save it when the context is freed. Use a separate file for each model and writer. |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

Set `LLAMA_MOE_LAYER_MAJOR=1` to try experimental layer-major prefill with the MoE cache on DeepSeek2, Qwen3 MoE and Llama MoE (including Mixtral). Hybrid architectures with recurrent or indexer state use the original schedule. Use a single sequence, F32 activations and a token batch larger than the physical ubatch. The default schedule remains active for unsupported configurations and single-ubatch requests.

Each layer processes all ubatches before the next layer starts. The default layer-major path uses a host buffer of `4 * batch_tokens * embedding_width` bytes and a synchronization and transfer per intermediate layer and ubatch. Check for `layer-major prefill` in the log and compare prompt throughput with the variable unset.

`--moe-cache-host-mib` adds an LRU tier in pinned host memory between the cache and the model files, for models that do not fit in RAM. Use it with `--moe-cache-mib` or `--moe-cache-fit`. It is allocated in chunks of up to 512 MiB, in pageable memory when pinning fails, and cut to the chunks that could be allocated. A miss of the cache that the tier holds is uploaded from it without a read of the model files. A miss of both is read from the mmap'd experts into a slot of the tier, and uploaded from there. The tier takes its RAM from the page cache: direct I/O (see below) is used when the experts do not fit in the RAM that the tier leaves. Layers whose experts are already in pinned memory (`-lm none`, `-lm mlock`, `-lm dio`) or all fit in the cache do not use the tier. Large batches (prompt processing) use the tier too: an expert that the tier has is uploaded from it, an expert that is read from the model files gets an unused slot of the tier, or else the slot of an expert that the cache also has. Large batches replace no other expert. The CPU share reads the mmap'd experts.

With the CUDA or the Vulkan backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. With a CPU share and the CUDA backend, the device picks the misses left to the CPU and passes them to the host from within the graph; the CPU computes them while the device computes the other experts. This needs all the cached layers on one device and threads (`-t`, `-tb`) that leave at least 2 CPUs free. When other programs use all the CPUs it is much slower than the lookup on the host. With a CPU share and the Vulkan backend the lookup stays on the host. This is not used with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| macOS and iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size`, `--batch-size` | A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. Where the cache keeps experts in the compute buffers while only small ubatches run (CUDA and HIP, up to 31 sequences), that memory is not lost during generation: the largest of 8192, 4096, 2048 and 1024 whose larger compute buffers take at most half of the memory left for the cache, and `--batch-size` is raised to it. A given `--batch-size` is kept and limits the ubatch. On other devices: `--batch-size` (at most 2048), when they take at most a quarter; else 1024 by the same test. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count. On an integrated GPU, where the experts and the cache share the RAM: `mmap`, when the host weights and 4 GiB more do not fit in the available RAM, or when loading them leaves less than 512 MiB, or less than a given `--moe-cache-mib`, for the cache |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, with the compute buffers that it uses, the log names the script below, which measures it. Not on an integrated GPU, and not when the host experts do not fit in the available RAM |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and it can run within the graph |
| `--moe-cache-host-mib` | Fit picks a host tier only for unlocked mmap (including `-lm auto` when it uses mmap) on GPUs with their own memory (not on integrated GPUs or Apple Silicon) when the host weights and buffers leave less than 4 GiB free. The tier gets the RAM left after the other host weights, host buffers, a 4 GiB reserve and, in `llama-server` and `llama-cli`, the prompt cache limit (`--cache-ram`, 8 GiB by default). A given size is kept and counts against the device cache budget on an integrated GPU or Apple Silicon. The log says when the experts are pinned or the RAM is short for the tier |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. On an integrated GPU also minus the host weights and buffers, but not the experts that stay in an unlocked mapping (`mmap`), as the page cache can drop them; with the CUDA backend 4 GiB of them count, so that some RAM stays free. With several devices the cache splits its size among them like the layers, by `--tensor-split` if it is given and by their free memory otherwise: the size is the largest that leaves the margin on each of them |

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | on | `0`: do not fill the cache with whole layers, front to back, when the context is created |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size and the RAM that the host tier leaves, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
| `LLAMA_MOE_ADAPTIVE` | off | Set to 1 to favor layers with a higher recent hit rate when choosing a victim on the host. |
| `LLAMA_MOE_PREFETCH` | off | Set to 1-64 to request up to that many experts from the next layer's previous single-token routing decision. |
| `LLAMA_MOE_RESERVE_MIB` | off | Target available system memory in MiB by resizing the host tier within its configured budget. |
| `LLAMA_MOE_IO_DEPTH` | unset | Set to 1-32 to order direct reads by file and offset and limit the number of in-flight reads. |
| `LLAMA_MOE_METAL_DIRECT` | off | Set to 1 to let Metal read a bounded subset of mapped expert tensors directly for batches that bypass the cache. |
| `LLAMA_MOE_PREFILL_DEVICE` | off | Set to 1 with layer-major prefill to keep intermediate rows on one GPU and enqueue copies on its backend. |
| `LLAMA_MOE_KV_PACK` | off | Set to 1 with token selection to pack retained KV rows before the second layer. |

### Host cache policy

Adaptive eviction and speculative prefetch both select host-side lookup. Test them independently against the default. The moving hit rate weights the eviction score by up to a factor of four. Prefetch issues page hints for mapped experts missing from both tiers. It skips direct I/O and never changes the router's expert IDs. On a model that repacks expert weights, use `--no-repack -lm mmap` to keep them mapped. Setting `LLAMA_MOE_CACHE_DIRECT_IO=0` can cause heavy paging on models larger than RAM.

With a positive reserve and `--moe-cache-host-mib`, the host checks memory every 16 decode calls. It releases one chunk below the target and can restore a chunk when at least 128 MiB beyond its size is available above the target. Resizing invalidates the affected host group's entries. GPU banks retain their initial capacity.

### Metal shared buffers

Metal runs assignment, fill and bookkeeping kernels on shared buffers. The kernels wrap the source of a fill without staging it, then copy only requested rows into the bank. Assignment with a CPU share or more than 1024 experts, unsupported fills and CPU callbacks still require host synchronization. Large source working sets and direct I/O use the host lookup path.

Direct Metal reads bypass the bank for uncached batches. Extra mappings are capped at 1 GiB in total and each tensor must fit within one eighth of current free device memory. They may increase page faults and slow down prompt processing. Look for `mapped ... expert tensors for direct Metal reads` at startup.

### Device prefill and KV packing

The device prefill buffer uses one reusable tensor per ubatch. It falls back to host storage for mixed devices, token selection, insufficient free memory or allocation failure. Check the log for `device prefill buffer`.

KV packing moves the first layer's retained rows into a contiguous prefix and rewrites subsequent layers' slot indices. It preserves absolute token positions. Transposed V caches and shared or nonmonotonic layouts skip packing. This reduces the occupied range, with attention lengths rounded to 256 slots. The allocated buffer size stays fixed.

### GGUF layout for SSD reads

Use the existing metadata copier to write dense tensors first and group expert weight tensors by numeric layer within one GGUF file. The operation preserves tensor bytes and expert IDs. It needs disk space for another copy and does not interleave individual experts across tensors.

```sh
python gguf-py/gguf/scripts/gguf_new_metadata.py input.gguf output.gguf --moe-layout
```

### Experimental token selection

Set both `LLAMA_MOE_LAYER_MAJOR=1` and `LLAMA_MOE_TSP_KEEP=50` to target 50% retention in the first prompt batch. Values from 1 to 99 enable approximate inference. Leave the second variable unset for full propagation. Use this for single-turn prompts starting at position zero with only the final token requesting logits. The layer-major restrictions above apply.

After layer 0, the last eight queries of each ubatch score earlier keys in that ubatch. The score sums softmax probabilities across queries and heads. The first token and the last eight tokens of each ubatch always remain, so actual retention can exceed the target. Later layers process the retained rows at their original positions. Removed KV slots are freed in every layer, including layer 0. The reserved KV buffer does not shrink.

This changes model outputs. Avoid prefix reuse and prompt editing with this option. Check quality and throughput on your workload before relying on it.

## Follow-up work

These items are open. The current options are experimental.

1. Measure Metal kernel time and overlap expert reads with compute. Compare prompt and decode throughput separately against the host path.
2. Replace the fixed 1 GiB direct mapping cap with a measured working set budget. Stress test under memory pressure and verify fallback before increasing the cap.
3. Track useful prefetches, wasted reads and latency. Disable predictions when they hurt throughput. Short M2 Pro tests showed a decode slowdown with prefetch enabled.
4. Validate device prefill on real supported weights. Check final logits against ordinary prefill with token selection off and measure synchronization stalls.
5. Tune adaptive eviction on changing workloads. Compare per-layer hit rates and end-to-end latency at equal cache sizes.
6. Extend host resizing to device banks. Account for KV and compute buffers, drain outstanding work before replacing banks, and test both shrink and recovery.
7. Add layer-major support for hybrid Qwen models, including qwen4exp. Preserve recurrent state and verify multi-batch decoding and prompt reuse before enabling it.
8. Reclaim unused KV allocation after packing. Check peak memory, subsequent context growth, and prefix reuse. Measure quality separately with token selection enabled.
9. Evaluate expert-level SSD layouts across gate, up and down projections. Preserve GGUF compatibility or use a separate index. Compare read amplification and verify tensor bytes.

Run CUDA correctness and performance tests on an NVIDIA GPU with limited VRAM. Compare the same model and cache sizes with CPU and Metal where possible.

## Known limitations

- Apple Silicon shares physical memory between CPU and GPU. Mapping weights cannot eliminate page faults when the active working set exceeds available memory. Mapping the full expert set exhausted Metal memory in a 32 GiB M2 Pro test.
- Removing prompt tokens changes the attention context. Token selection cannot guarantee identical output. Leave it disabled when exact retention is required. Packing alone does not shrink the allocated KV buffer.
- Metal tests cannot establish CUDA correctness, PCIe transfer cost or behavior under a discrete GPU memory limit. CUDA validation needs separate hardware.
- The optional PTQ1 CLI round-trip tests in gguf-py currently report three shape mismatches on the local build, also reproduced with the original test file. Investigate dimension preservation separately from the MoE layout test.
