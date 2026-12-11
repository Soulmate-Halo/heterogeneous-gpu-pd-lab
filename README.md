<p align=center>
  <a href=https://qlsoulmate.com><img src=assets/hostbox-group-qr-2026.jpg width=170 alt=QR></a><br>
  <b><a href=https://qlsoulmate.com>qlsoulmate.com</a></b> - GPU compute station, scan the QR to join the model-deployment group chat
</p>

# <img src="assets/soulmate-spirit.png" alt="Soulmate spirit" width="44" align="absmiddle"> Dense Acceleration · Heterogeneous GPU PD Lab

[中文](README_ZH.md)

## 🎬 GPU Heterogeneous Intro · Explainer Video (12 min · English voiceover + bilingual subtitles)

<video src="https://github.com/user-attachments/assets/fecf5d8a-95b2-4392-b6d0-aa14f9cc48e2" controls width="960"></video>

**⬇ Download the HD original (1080p · 60MB): [GPU Heterogeneous Build Explainer v24 · English](https://github.com/Soulmate-Halo/heterogeneous-gpu-pd-lab/releases/download/video-v24/gpu-heterogeneous-intro-v24-en.mp4)** — inline playback above is a 480p compressed preview (12 min 22 s, same content). The Chinese-narration original is still available: [v24 中文版](https://github.com/Soulmate-Halo/heterogeneous-gpu-pd-lab/releases/download/video-v24/gpu-heterogeneous-intro-v24.mp4)

Ten minutes on GPU heterogeneity: MoE mixture-of-experts basics, five build patterns, three real-hardware benchmarks (3080+Spark PD split, Qwen3.8 Flash EP, DS4.1 comparison), and the production-grade deployment takeaway.

> 📌 **Data methodology note:** All experiment results in this repository are **untuned raw numbers** — only the base stack's built-in optimizations are used, with no additional tuning applied. Comparing tuned figures from other open-source projects against these raw numbers is meaningless: those techniques are equally applicable to heterogeneous setups and are left off only to keep the measurements clean.

## Qwen3.8 Flash-Next V2: RTX 3080 + DGX Spark · 2026-10-06

> **▶ For AI deployment**: read [AI-BUILD.md](qwen38-flash-spark-3080/AI-BUILD.md) first — the image ships no weights by design, so `doctor` printing `MISSING` is expected, not a build failure. It lists which of the 5 assets repo tools can build and which must be supplied.

**DGX Spark handles Prefill alone; Spark and the RTX 3080 cooperate on Decode to accelerate decoding.** [Deployment guide](qwen38-flash-spark-3080/README.md) · [Bundle](qwen38-flash-spark-3080/)

| Metric | V2 | Spark solo baseline |
| --- | ---: | ---: |
| Prefill, three runs | 1030.80 / 1163.40 / 1161.10 tok/s | 1117.93 tok/s (2047 tokens) |
| Prefill mean | 1118.43 tok/s | 1117.93 tok/s (2047 tokens) |
| V2 aggregate Decode | **242.37 tok/s** | **107.60 tok/s** |
| V2 single-stream Decode | **62.00 tok/s** | **22.30 tok/s** |

The experimenter supplied the V2 Decode results and solo controls on 2026-10-06; raw benchmark logs, concurrency and workload details were not included in this revision. These reported values give approximately **2.25x aggregate** and **2.78x single-stream** Decode. The three public Prefill runs use 3600 prompt tokens; the solo Prefill control uses 2047, so they do not establish a strict Prefill speedup.

### Deployment diagram

```mermaid
flowchart LR
    A["API request"] --> P["DGX Spark / GB10<br/>Solo Prefill"]
    P --> D["Decode work distribution"]
    D --> G["RTX 3080 20GB<br/>Hot experts and main compute"]
    D --> S["DGX Spark / GB10<br/>Cold expert compute"]
    G <-->|"RDMA expert requests and results"| S
    G --> O["Output tokens<br/>Faster joint Decode"]
```

**The diagram shows the experimental division of work.** The frozen HTTP router selects a backend per request; it has no cross-host KV export/import interface and cannot seamlessly hand one request from Spark Prefill to 3080 Decode. Joint Decode uses RDMA compute cooperation between hot experts on the 3080 and cold experts on Spark, rather than polling two independent HTTP services. The container diagnostics disclose this reproduction limit.

Docker image: `ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/qwen38-flash-spark-3080:latest`. It includes CUDA 13 build tools, RDMA dependencies, pinned TVM-FFI, public sources, role commands and startup diagnostics. The first native build is cached on each host. Matching model assets, GPU drivers and RDMA must be prepared first; see [Docker deployment](qwen38-flash-spark-3080/README.md#docker-deployment).

[V2 metrics](qwen38-flash-spark-3080/evidence/v2-metrics.json) · [Performance notes](qwen38-flash-spark-3080/evidence/performance-v2.json)

## Qwen3.8 Flash-Next: RTX 3080 + AI Max 395 · 2026-10-06

> **▶ For AI deployment**: read [AI-BUILD.md](qwen38-flash-395-3080/AI-BUILD.md) first — `doctor engine` reporting 6 `MISSING` assets is by design (source and config only, no weights). It covers the one-click steps and the assets you must supply.

RTX 3080 20GB (OCuLink) computes hot experts and the dense main path; the AI Max 395 (8060S iGPU + Zen5 CPU with AVX-512) computes cold experts. The 3080 accelerates prefill about 3x. [Deployment guide & bundle](qwen38-flash-395-3080/)

| Metric | 395 + RTX 3080 | AI Max 395 solo baseline |
| --- | ---: | ---: |
| Prefill | **843.70 tok/s** | **273.04 tok/s** |
| Decode | **40.55 tok/s** | **41.33 tok/s** |

Exact figures: prefill 843.70 tok/s is the measured 16K-tier peak (C1_ts55_ub1024, 3080 holds 55% of layers, ub 1024; pp1K 612.40 / pp6K 797.00 / pp16K 843.70); decode 40.55 tok/s is the client-measured median (range 28~56 tok/s, rising with expert-cache hit rate 47% to 83%); solo baselines are exact. Decode runs mostly on the AI Max 395 in both deployments, so it stays flat; the gain is in prefill (~3.1x, 273.04 to 843.70 tok/s). The model is the 125B Qwen3.8-Flash-Next hybrid MoE (NVFP4), served by the Strata NVFP4 engine on a single host (mx7).

### Deployment diagram

```mermaid
flowchart LR
    A["API request"] --> E["Strata NVFP4 engine<br/>Port 8095"]
    E --> D["Expert work distribution"]
    D --> G["RTX 3080 20GB / OCuLink<br/>Hot experts and main compute"]
    D --> S["AI Max 395 / 8060S iGPU + Zen5 AVX-512<br/>Cold expert compute"]
    G <-->|"Expert requests and results"| S
    G --> O["Output tokens"]
```

## DS4.1 Flash-1017 · Latest three build plans (live measurements) · 2026-11-10

> 📌 **All three plans run DeepSeek-V4.1-Flash-1017.** Every figure in this section comes from the [Soulmate · Heterogeneous GPU](https://qlsoulmate.com/gear/) page; these are internal measurements of live production configurations and vary with input length and load. They follow a different methodology from the untuned raw numbers in the experiment sections below, so do not compare the two directly. The V12 deployment package is fully uploaded to ModelScope (link in the V12 section); the deployment images of V11 and M5 + 6000D are not yet released, and a placeholder is reserved under each of those plans.

| Metric | V11 · 4 Spark + 6000D | M5 + 6000D | V12 · 4 Spark + 2×6000D |
| --- | --- | --- | --- |
| Hardware | 4× DGX Spark + 1× RTX 6000D | Mac Studio M5 Ultra (256GB) + 1× RTX 6000D | 4× DGX Spark + 2× RTX 6000D |
| Context | 256K (up to 1M) | 256K (up to 1M) | 256K (up to 1M) |
| Single-stream Prefill | **10,286 tok/s** (30.9K input) | **9,743 tok/s** (100K input) | **16,174 tok/s** (dual-card total 18,899) |
| Hot Prefill (cache hit) | 26,286 tok/s | 25,743 tok/s | 37,164 tok/s |
| Single-stream Decode | **103 tok/s** (text; code 112) | **152 tok/s** | **112 tok/s** |
| Aggregate Decode | **406 tok/s** (32 concurrent) | **168 tok/s** (8 concurrent, total) | **428 tok/s** (32 concurrent) |
| Daily capacity | 2.7 billion tokens/day | 2.5 billion tokens/day | 3.5 billion tokens/day |
| Official-price daily value | ≈ 1,014 CNY/day | ≈ 800 CNY/day | ≈ 1,249 CNY/day |
| Base price | 241,500 CNY | 191,850 CNY | 305,600 CNY |
| Online trial | Open | Open | Coming soon |
| Deployment image | Reserved | Reserved | Reserved |

Definitions (all from the gear page): daily capacity follows the official definition (cache-hit, cache-miss input and output tokens are all counted), estimated at full load over 24 hours; the official-price daily value is converted at DeepSeek's official V4.1-Flash-1017 peak prices (per million tokens: 0.04 CNY for cache-hit input, 2 CNY for cache-miss input, 8 CNY for output), where output is counted at full aggregate Decode load and the input is split by a prefix cache hit rate of about 88% (a typical Agent / coding workload); hot Prefill is the effective speed on a prefix-cache hit, which the gear page derives as "single-stream Prefill + 16,000 tok/s" (V12 uses 37,164 directly); the base price is the sum of the second-hand hardware prices plus 40,000 CNY for deployment and tuning; used prices on 2026-11-09 were DGX Spark 34,350 CNY, RTX 6000D 64,100 CNY and M5 Ultra 87,750 CNY. Prices float with the market daily, and the live quote on the gear page prevails.

### V11: 4× Spark + single 6000D (4+1)

> **▶ For AI deployment**: the deployment image of this plan is **reserved and not yet released**. Do not assemble a deployment from this section on your own; the placeholder is [ds41-flash-v11/](ds41-flash-v11/), and AI-BUILD.md will be added in that directory once the image is released.

![V11 plan: 4 DGX Spark nodes form the TP4 inference cluster, Prefill and Decode both run inside the cluster, the RTX 6000D is the request entry and the expansion slot](assets/ds41-flash-1017-v11.png)

**Four DGX Spark nodes form a TP4 inference cluster where Prefill and Decode both run inside the cluster, and the RTX 6000D is the entry and the expansion slot.** It fits long documents, repository-scale code context and multi-user concurrency.

- **Inference cluster**: 4× DGX Spark (GB10 · 128GB unified memory), SGLang TP4; routed experts MXFP4, shared experts FP8; every node holds a full copy of the weights locally; the Engram tables are sharded 1/4 across the nodes.
- **Interconnect**: the nodes are linked by a switched ConnectX-7 200GbE RoCE network; Prefill and Decode finish inside the same cluster, so no KV crosses machines.
- **RTX 6000D (84GB)**: the request entry (it transparently forwards requests to the cluster) and the expansion slot; it does no inference compute at the moment.
- **Decode acceleration**: DSpark speculative decoding, with Recall on top. Recall stores the token sequences the server has seen by token ID only, copies the following content as a draft when the same prefix shows up and outputs it only after the main model verifies it, so the output is identical to running without it; it applies to requests with temperature=0 only.
- **Compared with V10**: in V10 the 6000D runs all Prefill and hands the KV over NIXL / RoCE to the Spark nodes for Decode; in V11 the cluster runs Prefill and Decode itself and the 6000D steps back to the entry role.
- **Deployment image**: reserved, the planned image name is `ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-v11`, not yet released.

### M5 + 6000D: Mac Studio M5 Ultra + single 6000D (PD separation)

> **▶ For AI deployment**: the deployment image of this plan is **reserved and not yet released**. Do not assemble a deployment from this section on your own; the placeholder is [ds41-flash-m5-6000d/](ds41-flash-m5-6000d/), and AI-BUILD.md will be added in that directory once the image is released.

![M5 + 6000D plan: the RTX 6000D runs Prefill, the Mac Studio M5 Ultra runs Decode, PD separation with a two-tier hot/cold KV cache](assets/ds41-flash-1017-m5-6000d.png)

**The RTX 6000D runs Prefill and the Mac Studio M5 Ultra (256GB unified memory) runs Decode, with PD separation and a two-tier hot/cold KV cache.** The single-stream output is the fastest and the machine is quiet and low power, so it suits an office deployment.

- **P side**: RTX 6000D (84GB), vLLM, Prefill-only FP4 slice.
- **D side**: Mac Studio M5 Ultra, local Decode with mlx-serve (MLX quantized weights), DSpark speculative decoding on by default.
- **KV handoff (stream while computing)**: the P side exports one KV block every 4096 computed tokens and sends it to the M5 through the front door, where a relay on the M5 assembles the blocks into an import package for mlx-serve; the two machines use ordinary Ethernet and do not depend on RDMA.
- **KV cache and front door**: the prefix cache on the M5 side has two tiers, hot in unified memory and cold on SSD; the front door runs on the P host, long inputs take the PD separation path and short inputs go straight to the M5.
- **Engram tables**: read remotely by the P side; the live configuration serves the tables from Engram shard servers on a fast network, and the M5 can also serve the tables directly, but the speed is limited by the link between the two machines.
- **Deployment image**: reserved, the planned image name is `ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-m5-6000d`, not yet released.

### V12: 4× Spark + dual 6000D (4+2) · 2026-11-25

> **▶ For AI deployment**: the deployment package of this plan is **fully uploaded to ModelScope**: [mate1510/V13-4p2-ds4.1-flash](https://www.modelscope.cn/models/mate1510/V13-4p2-ds4.1-flash). The V13 in that repository name is the packaging batch name; its content is this V12 plan (4 Spark + dual 6000D, 4+2). Follow the Download / One-click deploy instructions on the ModelScope page; the detailed commands are in [ds41-flash-v12/](ds41-flash-v12/). All 329 files, including the P-side `p/` tree and the `SHA256SUMS` manifest, were uploaded on 2026-12-01 and checked one by one against `SHA256SUMS`; run `deploy.sh verify` after downloading. The existing `ds41-flash-v8` image in this repository corresponds to the old 2026-09 PP2 build and does not apply to this plan.

![V12 plan: two RTX 6000D run Prefill, four DGX Spark nodes form a TP4 cluster that runs Decode](assets/ds41-flash-1017-v12.png)

**Two RTX 6000D cards form one Prefill instance for long inputs, four DGX Spark nodes run the in-house pico engine for Decode, and multi-turn conversations reuse the previous turn's session directly.** V12 is the latest build for the 4+2 hardware and fits high-concurrency long-context and multi-turn Agent workloads.

- **P side**: 2× RTX 6000D form one vLLM TP2 instance that computes only the first 21 layers of the model (a Prefill-only slice).
- **D side**: 4× DGX Spark run the in-house pico engine with one rank per node forming TP4, and the nodes are linked over RoCE; the dsfront front end handles scheduling and sessions, and DSpark speculative decoding is on. When a request does not take the PD path, pico runs both Prefill and Decode itself.
- **KV handoff**: the D side pulls the KV of the first 21 layers from the P side over NIXL, converts it into pico's KV format and imports it, then computes the remaining layers and starts Decode.
- **Front door and routing**: an in-house front-door proxy (port 8000) decides by prompt length whether a request takes the PD separation path and sends long inputs to the 6000D for Prefill first. The routing rules are still being tuned: the plan is to send to P only long inputs that have no reusable pico session and carry no images. Until the rules are settled, PD is off by default and pico serves requests directly.
- **Session reuse (hot reads)**: the dsfront session table keeps the computed KV of each session, so the next turn only computes the new content. Sessions with images can be reused too; image encodings are cached by content hash, so earlier images are not encoded again.
- **Engram tables**: the P side reads them remotely from 10 row servers on the four Spark nodes (layers L1 and L14, 5 slices each); on the D side every rank loads its own Engram shard locally.
- **Compared with V8**: the old 2026-09 V8 also ran its first stage on one vLLM TP2 instance across the two 6000D, with SGLang TP4/EP4 on the D side; V12 switches the D side to pico and adds the KV format conversion on import and session reuse. The "V8 (1017 edition)" published on 2026-11-10 described each card running its own Prefill instance; V12 replaces it.
- **Deployment package**: uploaded to ModelScope at [mate1510/V13-4p2-ds4.1-flash](https://www.modelscope.cn/models/mate1510/V13-4p2-ds4.1-flash) (the V13 in the repository name is the packaging batch name, and the content is this V12 plan), about 1.3 TB in total: the weights `weights/` (about 476 GB, a dealign variant of DeepSeek-V4.1-Flash-1017 and subject to the upstream DeepSeek model licence), the D-side docker image `d/spark-ds41f-1126.tar` (`spark-ds41f:1126`, 27.5 GB), the P-side `p/flare` and `p/core/` (about 358 GB), the Engram shards `d/engram-packed/rankN/` (about 52 GB per rank) with `engram-rows/`, the front-door proxy `proxy/` rootfs (13.5 GB), `deploy.sh`, `xy-v13.env.example` and `SHA256SUMS`; addresses and keys are not in the package and the user fills them into `xy-v13.env`. Download: `modelscope download --model mate1510/V13-4p2-ds4.1-flash --local_dir /opt/xy-v13`

## DS4.1 Flash V10: single 6000D accelerating 4× Spark (PD separation) · 2026-10-14

> **▶ For AI deployment**: read [AI-BUILD.md](ds41-flash-v10/AI-BUILD.md) first — a `verify_bundle.py` PASS does not mean it will run; the 130 GB role-image package and 232 GB weights are not in the repo and load separately. It covers the six steps and the common Engram/RoCE pitfalls.

**One RTX 6000D runs all Prefill (vLLM, 21/40-layer Prefill-only slice, TP1); four DGX Spark nodes run Decode (SGLang TP4); KV crosses hosts over NIXL/RoCE, and the Engram tables are served remotely by 8 shard servers on the Spark nodes.** This layout applies to any DS4.1 deployment when 6000D acceleration is available. GHCR image: `ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-v10:latest` — it ships the deployment configs, launch templates and verification scripts; the 130 GB vendor role-image package and the 232 GB weights are not included.

| Setup | Machines | Prefill tok/s | Aggregate Decode tok/s | Test basis |
| --- | --- | --- | --- | --- |
| **V10 (this)** | 1×6000D + 4×Spark | 100K input, C1/C2/C4/C8: **10082 / 10308 / 10372 / 10340** | 100K context, C8: **214.3**; short context C1/C4/C8: 81.7 / 186.7 / **260.5** | 2026-10-14 full-path proxy run |
| V8 | 2×6000D + 4×Spark | 32K input, C16/C24/C32: **16326.03 / 16297.20 / 16297.81** | short-code C32: **442.02** | 2026-09-21 seq32 batches |
| 4-node baseline | 4×Spark TP4, no 6000D | single stream **4138.75**; C4 **4451.46** | code C8: **323.24** | 4096-chunk baseline |

Input lengths, concurrency levels and workloads differ across the three rows; treat them as order-of-magnitude references only, not as a basis for cross-setup speedup ratios. The single 6000D in V10 sustains a marginal Prefill rate of **10,195 tok/s** (98.1 µs/token; one 88K prompt in 8.62 s), above the per-card share of the official dual-card TP2 deployment (12,996 tok/s); end-to-end aggregate (100K in / 500 out, C8) is **44.72 tok/s**.

[Full deployment record (Chinese)](ds41-flash-v10/DEPLOYMENT.zh-CN.md) · [Deployment guide](ds41-flash-v10/README.md) · [Dockerfile](ds41-flash-v10/Dockerfile)

```bash
docker pull ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-v10:latest
docker run --rm ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-v10:latest show-config
```

## DS4.1 Flash V8 Docker image (PP2 / PD separation) · 2026-09-30

> **▶ For AI deployment**: read [AI-BUILD.md](ds41-flash-v8/AI-BUILD.md) first — this is a patch/config image, not the 510 GB weights or private role images. It covers the one-click `verify` and the prerequisite that the target host already runs a DS4.1 cluster.

The reproducibility image is published at `ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-v8:latest`. It contains the frozen V8 cross-engine patches, final DSpark delta, runtime environment, and SHA256 evidence; it deliberately does not redistribute the 510 GB official weights or private role images.

- **P stage:** two RTX 6000D cards in vLLM TP2 (RTX 5500 Pro or RTX 6000 Pro are documented substitutes when validated).
- **D stage:** four DGX Spark/GB10 nodes in SGLang TP4/EP4, connected by NIXL; the overall design is PP2 with PD separation.

[Docker configuration and apply procedure](ds41-flash-v8/README.md) ? [Dockerfile](ds41-flash-v8/Dockerfile) ? [Compose template](ds41-flash-v8/compose.yml)

```bash
docker pull ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-v8:latest
docker run --rm ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/ds41-flash-v8:latest show-config
```


## Latest result · 2026-09-20 · DS4.1 Flash · V8 deployment: 16000+ tok/s Prefill, 442.02 tok/s aggregate Decode at C32

### DeepSeek-V4.1-Flash (DS4.1 Flash) · V8: 16000+ tok/s Prefill across three concurrency levels, 442.02 tok/s aggregate Decode at C32 · 2026-09-21

**The latest seq32 run of our V8 deployment for DeepSeek-V4.1-Flash (DS4.1 Flash) sustains over 16000 tok/s of P-stage batch Prefill throughput at C16, C24 and C32 with 32K inputs. Short-code C32 reaches 442.02 tok/s over the active Decode interval and 436.40 tok/s of end-to-end aggregate output.** These are separate workloads. Consistency here means one batch at each of three concurrency levels, not a repeated long-duration stability test.

**32K-input Prefill:**

| Input tokens | Concurrency | Success | Approximate P-stage batch Prefill, tok/s |
|---|---:|---:|---:|
| 32768 | C16 | 16/16 | **16326.03** |
| 32768 | C24 | 24/24 | **16297.20** |
| 32768 | C32 | 32/32 | **16297.81** |

**Short-code output:**

| Concurrency | Success | Aggregate active-Decode tok/s | End-to-end aggregate output tok/s |
|---|---:|---:|---:|
| C16 | 16/16 | **211.29** | 208.24 |
| C24 | 24/24 | **396.87** | 391.82 |
| C32 | 32/32 | **442.02** | 436.40 |

P-stage batch throughput includes P queuing: total input tokens divided by time from batch launch to the first telemetry sample confirming all P requests complete. It excludes D Decode and covers only the specialized Prefill front stage. Sampling every 0.5 seconds plus collection time makes this an approximate metric. Active-Decode throughput excludes the batch's initial first-text wait; end-to-end output includes waiting, handoff and generation. Neither is a sum of individual stream rates.

**What changed from V7:** the dual-6000D front stage remains vLLM TP2; the back stage changes from vLLM to **SGLang TP4/EP4**, with cross-engine NIXL cache-page and state adaptation. The tail-replay parameter drops from **1280 to 256 tokens**. This V8 follow-up also raises D running slots and Decode CUDA Graph `max_bs` from **12 to 32**, retaining DSpark 5, `flashinfer_cutlass`, disabled shared-expert fusion and D chunks of 2048. The original frozen V8 snapshot remains seq12; this section records the subsequently tested seq32 configuration.

All cases use an output budget of **1024 tokens**, allowing natural EOS; long inputs are exactly 8192 / 32768 tokens and the short-code prompt has 36 input tokens. Every request uses a unique cache salt. **All 216/216 requests across nine cases passed, plus four correctness gates and 16 post-warmup requests.** Earlier V7 and H20 records use different workloads, output budgets and timing, so this run supplies no matched cross-version or cross-system speedup ratio.

[V8 matrix CSV](data/deepseek-v4.1-flash-six-gpu-v8-seq32.csv) · [V8 sanitized timing evidence](data/deepseek-v4.1-flash-six-gpu-v8-seq32-evidence.json)

### Historical Prefill peak: 16698.30 tok/s (2026-09-18)

**Four DGX Sparks plus two RTX 6000Dpro GPUs reach a Prefill peak of 16698.30 tok/s. Per the experimenter’s September 18 correction, the displayed workload is 32768 input / 128 output / C12, with 12/12 requests completed.** The existing machine archive records the same numerical rate at C1; the C12 raw batch is pending.

### Why two 6000D GPUs can handle Prefill: PP2 with a TP2 front stage and TP4 back stage · 2026-09-21

**The six GPUs form a two-stage PP2 pipeline: two RTX 6000D GPUs use TP2 for long-input Prefill, and four DGX Sparks use TP4 to receive context and generate the response. DS4.1's dedicated Prefill path does not require the accelerator side to load the full model. Both 6000D GPUs can therefore cooperate on the entire long-input encoding path, concentrating compute where acceleration matters most.**

**Why does the model allow this?** DeepSeek-V4.1-Flash uses a causal encoder-decoder (CED). Long prompts pass through the encoder, and the decoder's global KV is projected from the encoder's final hidden states. The decoder therefore need not process the entire long prompt again. The official active-parameter counts are **8B** per Prefill token and **16B** per Decode token; generation still requires the complete encoder-and-decoder path. [Official model description](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash#introduction) · [Inference framework explanation](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)

```mermaid
flowchart LR
    IN["Long-input request"] --> P
    subgraph FRONT["PP2 front stage · TP2 · two RTX 6000D GPUs"]
        P["Dedicated Prefill path<br/>Complete long-input encoding"]
        G0["6000D 1<br/>Tensor shard"] <--> G1["6000D 2<br/>Tensor shard"]
        P --- G0
        P --- G1
    end
    P -->|"Context cache · NIXL handoff"| D
    subgraph BACK["PP2 back stage · TP4 · four DGX Sparks"]
        D["Receive context<br/>Replay the tail"] --> GEN["Full-model generation<br/>DSpark speculation"]
        POOL["Spark 1 · Spark 2 · Spark 3 · Spark 4<br/>Four-way tensor parallelism"] --- GEN
    end
    GEN --> OUT["Output tokens"]
```

TP2 means that two GPUs cooperate on the front stage; TP4 means that four Sparks cooperate on the back stage. **PP2 counts stages, while TP counts devices within each stage: 2 + 4 = 6 GPUs.** PP2 here describes the experimenter's two-stage organization. V7 connects same-engine P/D services through NIXL, while V8 adapts NIXL between vLLM and SGLang; generation runs the full model on the back stage without sending each new token back to the front stage.

**Figure 2 · Why Prefill can use the encoder path**

```mermaid
flowchart LR
    subgraph INPUTPATH["Long-prompt Prefill path"]
        PROMPT["All input tokens"] --> ENC["Causal encoder<br/>Accelerated by front-stage TP2"]
        ENC --> H["Final hidden states"] --> KV["Project context KV"]
        KV --> REPLAY["Receive cache on back stage<br/>Reconstruct bounded tail state"]
    end
    subgraph OUTPUTPATH["Decode path for new tokens"]
        NEW["New token"] --> FULL["Back-stage TP4<br/>Encoder + decoder"] --> NEXT["Predict next token"]
    end
    REPLAY --> FULL
    KV -.->|"Reuse context"| FULL
```

The 6000D pair carries the main computation over the full input. The Sparks reuse the prepared context and perform the implementation's required tail replay before generation. Large-memory hosts hold the complete generation path while compute GPUs handle the long-input matrix work.

**Figure 3 · Weight placement and memory roles**

```mermaid
flowchart TB
    MODEL["Complete DS4.1 model"] --> PW["Dedicated front-stage Prefill instance<br/>Encoder and required shared components"]
    MODEL --> DW["Back-stage generation instance<br/>Weights required for full generation"]
    PW --> P0["6000D 1<br/>TP2 shard 1"]
    PW --> P1["6000D 2<br/>TP2 shard 2"]
    DW --> DPOOL["Four Sparks · TP4<br/>Model shards + KV + generation workspace"]
    OMIT["Decoder weights unused by front-stage Prefill<br/>Need not reside on the 6000D pair"] -.-> PW
    E["Engram<br/>On-demand lookup and GPU staging"] -.-> PW
    E -.-> DW
```

**Fully using the pair for Prefill means assigning long-input encoding to both 6000D GPUs, without splitting that main path back onto the Sparks merely to fit the complete model.** Actual speed still depends on intra-stage communication, Engram lookup, chunking and cache handoff; this is not a measured claim of 100% GPU utilization. The 8B / 16B figures describe active parameters per token, not resident weight memory. TP sharding, external Engram storage and KV budgeting remain necessary in this experiment.

**The acceleration chain is: CED enables a specialized Prefill path → TP2 fits and computes the required weights jointly → the 6000D pair handles long-input batches → the large-memory TP4 back stage receives context and generates.** This explains why Prefill is the main improvement; measured peaks and matched controls follow below.

### System comparison: V8 and historical six-GPU, TP4 and H20 peaks · 2026-09-21

**The six-GPU entries include the new V8 32K/C32 result and the historical 16698.30 tok/s Prefill peak, alongside standalone TP4 and eight-H20 references.** All prices are USD references checked or converted on 2026-09-18; this update does not refresh quotations.

| Hardware / runtime | Workload: input / output / concurrency | Input throughput at this workload, tok/s | System price reference (USD; 2026-09-18) | Batch success |
| --- | --- | ---: | --- | ---: |
| Four Spark TP4 / SGLang | About 8K / 1 / C4; chunk 8192 | 5037.39 | **US$18,796** (four complete systems) | 4/4 |
| **Dual 6000D + four Sparks / V8 seq32** | **32768 / up to 1024 / C32** | **16297.81** | **US$38,146 + host and RAM (quote pending)** | **32/32** |
| **Dual 6000D + four Sparks / historical PP2 (TP2→TP4)** | **32768 / 128 / C12** | **16698.30** | **US$38,146 + host and RAM (quote pending)** | **12/12** |
| Eight H20-3e / SGLang | 8192 / 128 / C32 | 4918.82 | **Overseas from ~US$256,816**; China equivalent **US$193,499** | 64/64 |
| Eight H20-3e / vLLM | 24576 / 128 / C32 | 6974.62 | **Overseas from ~US$256,816**; China equivalent **US$193,499** | 64/64 |

V8 uses sampled P-stage batch throughput; the historical H20 entries use input throughput over complete-request wall time, with different workloads. These are individual measured references, not a common-metric performance ranking.

**Pricing basis (2026-09-18):** All prices in the table are USD. The [Bank of Russia daily rates](https://www.cbr.ru/currency_base/daily/?UniDbQuery.Posted=True&UniDbQuery.To=18.09.2026) are 1 USD = 84.5093 RUB and 1 CNY = 12.5788 RUB, implying 1 USD ≈ 6.718391 CNY. Calculations use the unrounded cross rate; displayed amounts are rounded to whole dollars. Converted China quotes and overseas seller listings are identified separately. Taxes, shipping and cluster networking are not normalized.

**Six-GPU cost breakdown:** Four Sparks at the [official US$4,699 unit price](https://forums.developer.nvidia.com/t/2-23-2026-price-change-announcement/361713) total **US$18,796**, each including 128GB unified memory and a 4TB SSD. The experimenter quotes CNY 65,000 per 6000D, approximately **US$9,675 each** or **US$19,350 for two**. The system cost is therefore **US$38,146 plus the dual-GPU host and RAM**. The latter covers CPU, motherboard, RAM, storage, chassis, PSU and cooling; its actual quote is still missing. **US$38,146 is the known subtotal, not a complete system price including the host and RAM.**

**Overseas H20 system and architecture:** [ServerICT lists a Dell PowerEdge XE9680](https://serverict.com/servers-gpu/dell/dell-h20-nvidia/) from RUB 21,703,313, approximately **US$256,816 and up**. Its configuration page lists **8×96GB H20 (768GB total), dual Xeon CPUs and 16×64GB DDR5 RDIMMs (1TB total)**. The entry SKU D-XE9680-H20-1-64GB lists 2×7.68TB SAS SSDs. The [Dell specification](https://www.delltechnologies.com/asset/en-ai/products/servers/technical-support/poweredge-xe9680-spec-sheet.pdf) confirms a 6U chassis, 500W H20 SXM5 GPUs and full NVLink connectivity; the [official NVSwitch support table](https://docs.nvidia.com/ai-enterprise/release-7/latest/infra-software/vgpu/features/nvswitch.html) places H20 96GB in the Hopper family and confirms NVSwitch support. This is a family listing; exact CPUs and delivered configuration require the seller quotation. The experimenter’s China quote of CNY 1,300,000 for a complete 8×96GB H20 server including RAM converts to approximately **US$193,499** and is not assumed to have the same configuration as the overseas system.

**Benchmark versus purchase model:** The [community benchmark](https://aik8s.run/ai-k8s/practices/deepseek-v41-flash-h20-day0/) used H20-3e reporting 143,771 MiB per GPU. As requested, the prices refer to an 8×96GB H20 purchase reference, not to that benchmark hardware.


**The six-GPU peak measures only the P stage; TP4 and H20 input rates include generation time, so these rows cannot be used to calculate hardware speedup ratios.** Input/output lengths, concurrency and speculation settings also differ. These are measured results, not hardware performance limits.

Scope: C12 and 12/12 in the six-GPU row follow the experimenter’s 2026-09-18 correction. The same numerical rate in the old archive is a **C1 P-stage record from 2026-09-17**, with **zero** additional P-side prefix-cache hits; TP4 has 12 formal Prefill batches across chunk sizes 2048 / 4096 / 8192, excluding warmup; H20 has 36 [core rounds per engine](https://aik8s.run/ai-k8s/practices/deepseek-v41-flash-h20-day0/), excluding warmup, historical-length and arrival-rate experiments. The TP4 peak batch contains 8194 + 8018 + 8019 + 7895 = **32126 input tokens**.

[Peak CSV](data/deepseek-v4.1-flash-six-gpu-v1-v7-peaks.csv) · [Per-batch metrics, formulas and source evidence](data/deepseek-v4.1-flash-six-gpu-v1-v7-peaks.json). Historical C1 archive calculation: 32768 / 1.962356 ≈ **16698.30 tok/s**; this single-request formula does not recompute the corrected C12 result. H20 input rates are recomputed from [original round timings](https://aik8s.run/assets/practices/deepseek-v41-flash-h20-day0/benchmark-summary.json): SGLang = 524288 / 106.588177; vLLM = 1572864 / 225.512473. Failed requests remain in the full-wall denominator.

### Matched V7 verification: complete C8 input-serving interval · 2026-09-21

| Input / output / concurrency | Four Spark TP4: input tok/s | Dual 6000D + four Sparks: input tok/s | Speedup |
| --- | ---: | ---: | ---: |
| 8192 / 512 / C8 | 1720.90 | **7812.43** | **4.54×** |
| 32768 / 512 / C8 | 1699.75 | **13300.06** | **7.82×** |

This is **aggregate input throughput across the Prefill serving stage**: all input tokens / (latest first text − earliest request start), including Prefill, transfer, replay and queuing. Both paths reuse the same D service with **512 output tokens, C8 and two-batch means**; code templates match but random prefixes differ. This measures the complete input-serving interval, not isolated GPU kernels.

| Input / output / concurrency | TP4 mean TTFT | Six-GPU mean TTFT | Wait reduction |
| --- | ---: | ---: | ---: |
| 8192 / 512 / C8 | 21.711 s | **5.103 s** | **76.5%** |
| 32768 / 512 / C8 | 86.541 s | **11.596 s** | **86.6%** |

**12K+ is verified at three concurrency levels:** a separate formal code matrix with 32K input and 512 output reaches **12804.59 / 13173.51 / 13814.56 tok/s** at C4 / C8 / C12. The matrix completed **100/100 requests**; the matched C8 comparison above uses independent batches.

**V8 seq32 settings:** PP2 organization with vLLM TP2 Prefill and SGLang TP4/EP4 Decode; cross-engine NIXL; D running slots and Decode Graph `max_bs` **32**, D chunks **2048**, tail-replay parameter **256**; DSpark **5**, `flashinfer_cutlass`, shared-expert fusion disabled. V7 settings and failures remain in the historical report sections.

[**V1–V8 evolution, full comparisons and operating limits**](results/deepseek-v4.1-flash-six-gpu-v1-v7.md) · [Data](data/deepseek-v4.1-flash-six-gpu-v1-v7.csv) · [Sanitized evidence](data/deepseek-v4.1-flash-six-gpu-v1-v7-evidence.json). Decode results and failure records remain in the detailed report.

## Latest research finding · 2026-09-14

**The fastest pair depends on how compute and memory are allocated.** Experiments show a relationship: capacity constrains placement, while compute and transfer time determine which placement is fast. The fastest measured profiles for different models and accelerators have an explainable structure. The selection method can be **calculated, reasoned about and reused**; exact ratios still need calibration, and no universal cross-model formula has been established.

**September 14 result: Qwen3.8-Flash-Next NVFP4, RTX 6000D + DGX Spark, 8K Prefill 8157.74 tok/s and C6 aggregate output 414.90 tok/s.** These are different workloads on the same capacity profile. The study also tested **specially proportioned PP2 layer splitting**: 8K Prefill **8696.94**, C6 aggregate output **284.56**. Maximum Prefill and maximum generation throughput favor different allocations.

| Metric / workload | 6000D standalone | Spark standalone | Pair: capacity profile | Pair: special PP2 split |
| --- | --- | --- | --- | --- |
| 4K Prefill · C1 | **7831.64** | **1117.93** | **8016.63** | 7538.10 |
| 8K Prefill · C1 | **7831.64** | **1117.93** | **8157.74** | **8696.94** |
| C6 aggregate output (includes TTFT) | **41.00** (single-stream) | **107.60** (aggregate) · **22.30** (single-stream) | **414.90** | 284.56 |

**Standalone notes (measured 2026-10):** 6000D standalone Prefill measured **7831.64 tok/s** with **41 tok/s** single-stream decode; the Spark standalone figures come from the 2026-10-06 3080+Spark control experiment (NVFP4 weights / FP8 KV), Prefill **1117.93 tok/s** being the mean of three 2047-token runs (1030.80 / 1163.40 / 1161.10). Standalone numbers are single-point representative values, not bucketed by 4K/8K, and differ in methodology from the pair results (input length, concurrency, TTFT inclusion) — treat as order-of-magnitude reference.

**Parameters of that pair:** vLLM nightly; NVFP4 MoE weights / fp8_e4m3 KV; context 65536; concurrency limit 6; Prefill chunk 2048; MTP 3 + full draft vocabulary; capacity profile GMU 0.99 and KV pool 198332 tokens. Prefill uses C1 at 4K–32K; serving emits 256 tokens/request with 3 measured rounds + 1 warmup, **63/63 successful requests** over C1–C6. PP2 has 8 GiB KV per device; exact layer allocation stays private.

The **8157.74 / 414.90** profile concentrates computation on the 6000D and resident PLE lookup on Spark; the **8696.94 / 284.56** profile splits computation across both GPUs. Aggregate output includes TTFT and is not pure-phase Decode throughput; the 4K 8016.63 figure selects the second steady-state run. [Full parameters and results](results/qwen3.8-flash-next-spark-6000d.md) · [CSV](data/qwen3.8-flash-next-spark-6000d.csv)

**Put a small-VRAM card and a large-memory host to work together.**

- **9B: pair Prefill is 34.0% faster than the 3060 alone and 119.6% faster than the 395 alone.**
- **27B: 3080 + DGX Spark Prefill is 44.03% faster than this 3080 standalone.** 8K input / 128 output, no speculation.
- **27B long context: pair Prefill at 64K reaches 2.33 times the 395 alone; 98K goes from timeout to completion.**

A small-VRAM NVIDIA card (RTX 3060 12GB / RTX 3080 20GB) plus a large-memory partner can run large-model inference together. Five routes: RTX 3060 12GB + AMD AI Max+ 395, RTX 3080 20GB + 395, RTX 3080 20GB + DGX Spark GB10, RTX 6000D + DGX Spark GB10, and dual RTX 6000Dpro + four DGX Sparks for six-GPU PD. **Dense Acceleration** means both devices compute the same stage of the same model at once. Current release **v1.6**, seven public milestones, plus local Spark addenda dated 2026-09-11, 2026-09-14 and 2026-09-18, without a new public version. Deployment commands, patches, endpoints, and the layer-allocation policy stay private.

C1–C6 means 1 to 6 concurrent requests; C1 is single-stream. Aggregate is the combined speed of the streams that are running together. Speeds are tok/s unless a row names TTFT.

## Direct comparison: single card, single host, pair

On 9B, the 3060 + 395 pair is the local cell with both a single-card and a single-host control, and the pair is faster than both. On 27B Q4_K_M, DGX Spark is measured only as a 3080 + Spark pair versus this 3080; Spark standalone is **not tested** (not invented).

### 9B Dense Acceleration · Ornith 9B · Q6_K · RTX 3060 12GB + 395

`llama-bench` pp5064 / tg128. Data: [benchmark-results.csv](data/benchmark-results.csv). Record: [v2.4 fused layer pipeline](results/v2.4-fused-layer-pipeline.md). Lift = pair ÷ denominator − 1.

| Metric | 3060 card | 395 host | 3060 + 395 pair | vs 3060 | vs 395 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill (tok/s) | 1589.00 | 970.00 | **2129.69** | **+34.0%** | **+119.6%** |
| Decode (tok/s) | 43.87 | 31.27 | **50.73** | **+15.6%** | **+62.2%** |

### DGX Spark · 27B Q4_K_M · RTX 3080 20GB + Spark GB10

Highest Prefill and highest Decode are **different working profiles**. In the Decode-first profile, the pair and the standalone card each use separately tuned speculation settings. The tables compare each profile and input length separately. Data: [qwen27b-spark-3080-profiles.csv](data/qwen27b-spark-3080-profiles.csv). Record: [Spark + 3080 profiles](results/qwen3.8-27b-spark-3080-profiles.md).

**Highest Prefill confirmed — 8K in / 128 out, no speculation** (median of three measured runs after warmup; warmup excluded). Retest of the same profile: 1601.05 / 17.41.

| Metric | 3080 standalone | Spark standalone | 3080 + Spark | vs 3080 |
| --- | ---: | ---: | ---: | ---: |
| Prefill (tok/s) | 1113.13 | not tested | **1603.20** | **+44.03%** |
| Decode (tok/s) | 33.36 | not tested | 17.62 | **-47.18%** |

**Decode-first, DFlash2 — 2K in / 128 out** (3080 standalone uses its own DFlash2 tuning; not the Prefill-confirmed profile).

| Metric | 3080 standalone | Spark standalone | 3080 + Spark | vs 3080 |
| --- | ---: | ---: | ---: | ---: |
| Prefill (tok/s) | 1042.97 | not tested | 1153.95 | **+10.64%** |
| Decode (tok/s) | 60.37 | not tested | **63.97** | **+5.96%** |

**Decode-first, DFlash2 — 8K in / 128 out** (same Decode-confirmed profile as the 2K row; 2K and 8K are not mixed).

| Metric | 3080 standalone | Spark standalone | 3080 + Spark | vs 3080 |
| --- | ---: | ---: | ---: | ---: |
| Prefill (tok/s) | 1015.15 | not tested | 1124.32 | **+10.75%** |
| Decode (tok/s) | 58.36 | not tested | 49.20 | **-15.70%** |

Balanced serving C1–C6 has **no** 3080 standalone and **no** Spark standalone concurrency control, so this page does not claim a pair gain for those rows. Full C1–C6 tables and timing definitions are under [27B-SPARK-01](#27b-spark-01--qwen38-27b--q4_k_m--rtx-3080-20gb--dgx-spark-gb10).

## Results map

Each row is one experiment: short headline, then the record. Full figures sit in [Experiment data](#experiment-data).

| Approach | Experiment | Headline | Record |
| --- | --- | --- | --- |
| Six-GPU PD | DS41-6GPU-01 · DeepSeek-V4.1-Flash · dual 6000D + four Sparks | V8: 32K Prefill **16000+ tok/s**; short-code C32 aggregate Decode **442.02 tok/s**; V1–V8 | [Report](results/deepseek-v4.1-flash-six-gpu-v1-v7.md) |
| Dense Acceleration | 9B-PIPE-01 · Ornith 9B · Q6_K · 3060 + 395 | Pair Prefill **2129.69** / Decode **50.73** tok/s; beats 3060 and 395 | [Record](results/v2.4-fused-layer-pipeline.md) |
| Layer-split loading | 27B-LONG-01 · Qwen3.8-27B · UD-IQ3_XXS · 3060 + 395 | vs 395: pp4096 **658.52** vs 313.28 (**+110.2%**) | [Record](results/qwen3.8-27b-dual-machine-pd.md) |
| Phase-separated PD | 9B-PD-01 · Ornith 9B · Q6_K · 3060 + 395 | vs 395 serving: TTFT **3.496 s** vs 5.879 s (**-40.5%**) | [Record](results/v1.0-independent-pd.md) |
| Phase-separated PD | 27B-PD-01 · Qwen3.8-27B · Q4_K_M · 3080 + 395 | vs 395 serving C1: TTFT **1073 ms** vs 4825 ms; Prefill **1000.6** vs 207.2 (4.83×) | [Record](results/qwen3.8-27b-dual-machine-pd.md) |
| Remote KV pool | 27B-KV-01 · Qwen3.8-27B · Q4_K_M · 3080 + 395 | C1 → C6 aggregate Decode: C (395 Decode) 33.55 → 63.84; D (3080 Decode) 63.2 → 116.3 tok/s | [Record](results/qwen3.8-27b-dual-machine-pd.md) |
| MoE PD | ORNITH-PD-01 · Ornith-1.5-35B-A3B · IQ4_XS · 3080 + 395 | 100K, C1 → C6: 395 aggregate Decode 23.33 → 148.20 (6.35×); 42/42 | [Record](results/ornith-1.5-35b-a3b-dual-machine-pd.md) |
| MoE fused draft | ORNITH-PD-02 · Ornith-1.5-35B-A3B · IQ4_XS · 3080 + 395 | 3080 Prefill **4173.47**; 395 + DFlash single-stream Decode **114.86** tok/s; 107/114 (93.86%) | [Record](results/ornith-1.5-35b-a3b-fused-dflash-pd.md) |
| Single-server split | FLASH-SPLIT-01 · Qwen3.8-Flash · Q4 · 3080 + 395 | Best C4: Prefill 633.685, Decode 71.185, total 338.270 tok/s | [Record](results/qwen3.8-flash-q4-layer-split.md) |
| Dual-device pair | 27B-SPARK-01 · Qwen3.8-27B · Q4_K_M · 3080 + Spark | Prefill **1603.20** vs 3080 1113.13 (**+44.03%**); 2K Decode **63.97** | [Record](results/qwen3.8-27b-spark-3080-profiles.md) |
| Capacity balancing / special layer split | FLASH-SPARK-01 · Qwen3.8-Flash-Next · NVFP4 · 6000D + Spark | 8K Prefill **8157.74**; C6 aggregate output **414.90**; PP2 **8696.94 / 284.56** separately | [Record](results/qwen3.8-flash-next-spark-6000d.md) |
| External reference | EXT-DGX-01 · Qwen3.5 9B / TQ3_4S; Qwen3.8-27B / NVFP4 | Community Spark figures, background only | [Record](results/dgx-spark-community-control.md) |

## Why Dense Acceleration is this repository's focus

Three advantages, one bound.

1. In this repository, Dense Acceleration is the 9B cell where the pair beats both standalones. Prefill 2129.69 vs 3060 1589.00 (+34.0%, ÷ 1589.00) and vs 395 970.00 (+119.6%, ÷ 970.00); Decode 50.73 vs 43.87 (+15.6%) and vs 31.27 (+62.2%). The extra is real 395 compute. A second local dense pair is RTX 3080 20GB + DGX Spark GB10, Qwen3.8-27B Q4_K_M: Prefill-confirmed 8K/128 no speculation, pair Prefill **1603.20** vs this 3080 1113.13 (**+44.03%**, ÷ 1113.13). Only 9B has both standalone baselines; Spark has no Spark standalone baseline, so +44.03% is not a win over every standalone device.

2. The ceiling of phase-separated PD is the accelerator card's own raw compute. 27B-PD-01 pair Prefill 1000.6 reaches 82% of the 3080 llama-bench raw 1228.53, and 1210.6 with the checkpoint off is 98.5% of that ceiling. Those raw and serving figures are **not the same method**. Decode barely moves in these early single-stream PD tests (9B: 30.28 vs 30.24; 27B: 38.75 vs 36.33). PD schedules the stages separately; DS41-6GPU-01 now demonstrates aggregate serving gains with long-input concurrency, so those early results do not generalize to every PD workload.

3. Dense Acceleration does not require the accelerator card to hold the whole model. Layer-split loading in 27B-LONG-01: pp4096 658.52 vs 395 313.28, pp65536 319.10 vs 136.69, pp98304 from a 900 s timeout to 225.10.

4. Bound: a full single-card plus single-host pair of controls exists only for the 9B Q6_K + RTX 3060 cell (D1). The 27B Spark pair has a matched 3080 standalone at the confirmed Prefill profile, but no Spark standalone baseline. Dense overlapping-pipeline controls on the 395 host for 27B and MoE remain on the roadmap. The dense region needs neighbouring micro-batches to run offset (an overlap window); whatever cannot enter the window belongs to the sparse region, which only has to hold the model.

The early single-stream PD results below are not a universal no-Decode-gain rule: DS41-6GPU-01 now measures aggregate serving gains under long-input concurrency.

## How the system works

The problem first, then the method.

A consumer card computes fast, but its VRAM is small and a larger model does not fit; a large-memory host holds any model, but computes slowly. The fix is to have both devices compute the same stage of the same model at the same time; this is **Dense Acceleration**. The accelerator card holds the front-stage layers and computes them; the large-memory host holds the rear-stage layers and the intermediate state, and computes that half. The point of the **dense region** is timing: neighbouring micro-batches run offset, so at any moment both devices have work. Whatever cannot fit into the overlap window belongs to the **sparse region**: hold the whole model and carry the context capacity.

![Base architecture: a prompt enters the async micro-batch queue, the small-VRAM card computes the front-stage layers, the large-memory host computes the rear-stage layers and state, and inside the Dense Region both devices work on neighbouring micro-batches at the same time](assets/base-architecture.png)

<details>
<summary>The mermaid source for this diagram (paste it into mermaid.live to view)</summary>

```text
flowchart LR
    P["Prompt"] --> Q["Async micro-batch queue"]
    subgraph D["Dense Region — concurrent active window"]
        direction LR
        N["Small-VRAM accelerator<br/>front-stage layers"] -->|"current micro-batch"| A["Large-memory host<br/>rear-stage layers and state"]
    end
    Q --> N
    A --> O["Decode and result stream"]
    N -.->|"next micro-batch overlaps"| A
```

</details>

What this is not: it is not running layers one after another, not tensor parallelism, not two devices computing the same layer twice, and not the kind of independent PD that uses the 395 as a remote KV store.

![Dense Acceleration structure](assets/dense-region-structure.png)

## How the devices divide work

395-host experiments use the five splits below. RTX 3080 20GB + DGX Spark GB10 is the same pair at three working profiles. Short result, then the record.

| Division of work | Accelerator card | Partner device | Short result | Experiment |
| --- | --- | --- | --- | --- |
| Dense Acceleration | Front-stage layers, same stage as the host | AI Max+ 395 rear-stage layers and state | Pair beats 3060 and 395: Prefill 2129.69 tok/s | [9B-PIPE-01](results/v2.4-fused-layer-pipeline.md) |
| Layer-split loading | Holds and computes only the front-stage layers | AI Max+ 395 holds the rear-stage layers | vs 395: pp4096 658.52 vs 313.28 (**+110.2%**) | [27B-LONG-01](results/qwen3.8-27b-dual-machine-pd.md) |
| Phase-separated PD | Does all Prefill | AI Max+ 395 does Decode | Faster first token; Decode barely moves | [9B-PD-01](results/v1.0-independent-pd.md), [27B-PD-01](results/qwen3.8-27b-dual-machine-pd.md), [ORNITH-PD-01](results/ornith-1.5-35b-a3b-dual-machine-pd.md), [ORNITH-PD-02](results/ornith-1.5-35b-a3b-fused-dflash-pd.md) |
| Remote KV pool | Prefill; configuration D, the 3080 decodes | AI Max+ 395 remote KV; configuration C, the 395 decodes | C Decode 33.55 → 63.84; D 63.2 → 116.3 | [27B-KV-01](results/qwen3.8-27b-dual-machine-pd.md) |
| Single-server split | Tensor split 0.38 inside one llama-server | AI Max+ 395 tensor split 0.62 | C4 Prefill 633.685, Decode 71.185 tok/s | [FLASH-SPLIT-01](results/qwen3.8-flash-q4-layer-split.md) |
| Prefill-first, no speculation | Computes the same model together with Spark | DGX Spark GB10 with the 3080 | Prefill **1603.20** vs 1113.13 (**+44.03%**); Decode 17.62 vs 33.36 | [27B-SPARK-01](results/qwen3.8-27b-spark-3080-profiles.md) |
| Decode-first, DFlash2 | Computes the same model together with Spark | DGX Spark GB10 with the 3080 | 2K Decode **63.97** vs 60.37; 8K 49.20 vs 58.36 | [27B-SPARK-01](results/qwen3.8-27b-spark-3080-profiles.md) |
| Balanced serving, DFlash2 | Computes the same model together with Spark | DGX Spark GB10 with the 3080 | C1–C6 aggregate Prefill 1086.44–1097.40, Decode 24.77–47.69; 126/126; no standalone C1–C6 | [27B-SPARK-01](results/qwen3.8-27b-spark-3080-profiles.md) |
| Flash capacity balancing / special layer split | RTX 6000D main computation; allocated compute in PP2 | Spark resident PLE lookup; allocated compute in PP2 | 8K Prefill / C6 output: capacity **8157.74 / 414.90**; PP2 **8696.94 / 284.56** | [FLASH-SPARK-01](results/qwen3.8-flash-next-spark-6000d.md) |

Only Dense Acceleration is both devices computing the same stage at once in the 395 matrix. The Spark pair also has both devices computing the same model together; its Prefill gain is versus this 3080 standalone only, and there is no Spark standalone baseline.

## Hardware routes and the six experiment cells

This is an experiment coverage map across four hardware routes, not a unified ranking under one load. Route 1 is RTX 3060 12GB + AMD AI Max+ 395. Route 2 is RTX 3080 20GB + 395. Route 3 is RTX 3080 20GB + DGX Spark GB10. Route 4 is RTX 6000D + DGX Spark GB10. The six cells split by how much VRAM the running model needs versus the accelerator's VRAM into fits easily, fills the card, and does not fit; each 395-host cell targets five configurations: RTX 3060 alone, RTX 3080 alone, AI Max+ 395 alone, 3060 + 395, and 3080 + 395. Within a cell the model, quantization, prompt, context, concurrency, and metrics must match; a card that cannot hold the model is itself a valid result, and a smaller model or a harsher quantization may not be substituted to manufacture a baseline. The repository holds no RTX 3090 measurements at all; that card was ruled out during selection.

| Item | Route 1: RTX 3060 12GB + 395 | Route 2: RTX 3080 20GB + 395 | Route 3: RTX 3080 20GB + DGX Spark | Route 4: RTX 6000D + DGX Spark |
| --- | --- | --- | --- | --- |
| Releases covered | v1.0 → v1.1 | v1.2 → v1.6 | 2026-09-11 addendum (still v1.6) | 2026-09-14 addendum (still v1.6) |
| VRAM and what fits | 12GB, only the 9B dense tier fits; 27B fits only as an IQ3 layer split | 20GB, 27B Q4 fits, and that is what makes the MoE layer splits possible | 20GB 3080 plus Spark GB10; 27B Q4 on this pair | 6000D computation plus resident Spark PLE table; special PP2 layer split also measured |
| Models run | Ornith 9B dense Q6_K; Qwen3.8-27B IQ3 | Qwen3.8-27B dense Q4; Ornith-1.5-35B-A3B and Qwen3.8-Flash | Qwen3.8-27B dense Q4_K_M | Qwen3.8-Flash-Next NVFP4 |
| Experiment IDs | 9B-PD-01, 9B-PIPE-01, 27B-LONG-01 | 27B-PD-01, 27B-KV-01, 27B-DRAFT-AUDIT-01, ORNITH-PD-01, ORNITH-PD-02, FLASH-SPLIT-01 | 27B-SPARK-01 | FLASH-SPARK-01 |
| Headline | Pair Prefill 2129.69 tok/s vs 3060 1589.00 / 395 970.00; 27B-LONG vs 395 **+110.2%** at pp4096 | Serving PD TTFT 1073 ms vs 395 4825 ms; remote KV and MoE C1–C6 | Prefill **1603.20** vs 3080 1113.13 (**+44.03%**); 2K Decode **63.97**; C1–C6 126/126; Spark standalone not tested | 8K Prefill **8157.74**; C6 aggregate output **414.90**; PP2 **8696.94 / 284.56** |

Spark cells with no local measurement are marked not yet tested; 395 figures are not copied into those Spark cells, and community NVFP4 rows are not used as Spark-route evidence.

| Cell | Question | 395 route measured | Spark route measured |
| --- | --- | --- | --- |
| **D1 Dense · fits easily**<br>Ornith 9B · Q6_K · RTX 3060 | With the model held comfortably on the card, can a dense pipeline actually beat the faster card, rather than just add capacity? | **Verified**: 9B-PIPE-01 has both the 3060 single-card and the 395 single-host controls, and the pair beats both. [Record](results/v2.4-fused-layer-pipeline.md) | Not yet tested locally. |
| **D2 Dense · fills the card**<br>Qwen3.8-27B · Q4_K_M · RTX 3080 | With VRAM nearly full, which wins: the whole model on one card, separated phases, or a layered dense route? | **Verified**: 27B-PD-01, 3080 Prefill + 395 Decode while serving; TTFT vs 395 drops more than three quarters; C1–C6 all pass. [Record](results/qwen3.8-27b-dual-machine-pd.md) | **27B-SPARK-01**: Prefill **1603.20** vs 3080 1113.13 (**+44.03%**); Decode-first 2K **63.97**; balanced C1–C6; Spark standalone not tested. [Record](results/qwen3.8-27b-spark-3080-profiles.md) |
| **D3 Dense · does not fit**<br>Qwen3.8-27B · UD-IQ3_XXS · RTX 3060 | When one card cannot finish the job, can splitting the model finish it and still beat the 395? | **Verified**: 27B-LONG-01 vs 395 **+110.2%** / **+133.4%** at 4K / 64K; 98K timeout → 225.10. [Record](results/qwen3.8-27b-dual-machine-pd.md) | Not yet tested locally. |
| **M1 MoE · fits easily**<br>model and quantization TBD | With few active parameters and VRAM to spare, does MoE routing overhead eat back the time the overlap saves? | Planned (see Roadmap). | Not yet tested locally. |
| **M2 MoE · fills the card**<br>Ornith-1.5-35B-A3B · IQ4_XS · RTX 3080 | With MoE nearly filling the 3080, is phase separation stable, and would a dense overlap on top add anything? | **Verified**: ORNITH-PD-01 42/42, 100K Decode 23.33 → 148.20 ([record](results/ornith-1.5-35b-a3b-dual-machine-pd.md)); ORNITH-PD-02 Prefill 4173.47, Decode 114.86 ([record](results/ornith-1.5-35b-a3b-fused-dflash-pd.md)). | Not yet tested locally. |
| **M3 MoE · does not fit**<br>Qwen3.8-Flash · Q4 · RTX 3080 pilot | When the total footprint exceeds both control cards, can splitting by layer or by expert keep it running, keep throughput, and keep the output correct? | FLASH-SPLIT-01 pilot: C4 Prefill 633.685, Decode 71.185 tok/s. Full experiment planned. [Pilot record](results/qwen3.8-flash-q4-layer-split.md) | **FLASH-SPARK-01**: 6000D + Spark, Flash-Next NVFP4; capacity **8157.74 / 414.90**, special PP2 **8696.94 / 284.56** (8K Prefill / C6 output). Different model revision and quantization from the 3080 Q4 pilot. [Record](results/qwen3.8-flash-next-spark-6000d.md) |

**New fifth route: 2×RTX 6000Dpro + 4×DGX Spark, DeepSeek-V4.1-Flash, V8 cross-engine PD.** The matched V7 TP4 controls and new V8 seq32 matrix extend the large-capacity MoE (M3) evidence. [Six-GPU results](results/deepseek-v4.1-flash-six-gpu-v1-v7.md).

## Experiment data

One small table per experiment; this is the only place on the front page that holds complete figures. Figures are copied from `results/` and `data/`; if this page and a record disagree, the record and the CSV win. A gain is "pair result ÷ control result − 1", and TTFT is written as how much it dropped. llama-bench raw compute and serving end-to-end are not raced as one method.

**Dense Acceleration.** 9B-PIPE-01 has both a 3060 single-card control and a 395 single-host control. 27B-SPARK-01 has a matched 3080 standalone at the confirmed Prefill profile and no Spark standalone baseline. Highest Prefill is +44.03% versus this 3080 standalone only.

### DS41-6GPU-01 · DeepSeek-V4.1-Flash · four Sparks + dual 6000Dpro

**The latest deployment is V8 seq32, organized as PP2 with vLLM TP2 at the front and SGLang TP4/EP4 at the back.** See the opening tables for Prefill consistency across three concurrency levels, C32 output and system references. [V1–V8 evolution, all nine cases, historical controls and timing definitions](results/deepseek-v4.1-flash-six-gpu-v1-v7.md).

### FLASH-SPARK-01 · Qwen3.8-Flash-Next · NVFP4 · RTX 6000D + DGX Spark

The pair completes both capacity balancing and **specially proportioned PP2 layer splitting**. Respective 8K Prefill results: **8157.74 / 8696.94 tok/s**; C6 aggregate output: **414.90 / 284.56 tok/s**. Prefill and generation use different input workloads. Full per-stream Decode, TTFT and parameters are in the [record](results/qwen3.8-flash-next-spark-6000d.md).

| Concurrency | Capacity: aggregate output | Capacity: mean stream Decode | PP2: aggregate output | Measured requests per profile |
| --- | --- | --- | --- | --- |
| C1 | **94.82** | 108.13 | 81.79 | 3/3 |
| C2 | **172.68** | 97.07 | 138.66 | 6/6 |
| C3 | **232.38** | 87.77 | 166.21 | 9/9 |
| C4 | **296.14** | 82.91 | 205.31 | 12/12 |
| C5 | **315.92** | 79.15 | 251.35 | 15/15 |
| C6 | **414.90** | 76.89 | 284.56 | 18/18 |

Each profile completes **63/63 measured requests**; C6 alone is 18/18. Aggregate output includes TTFT; output is fixed at 256 tokens. Completion does not certify semantic accuracy of every answer.

### 9B-PIPE-01 · Ornith 9B · Q6_K · asynchronous layered Dense Acceleration

Accelerator RTX 3060 12GB; model Ornith 9B, weight quantization Q6_K (the records and CSV label this tier "9B · Q6_K"), `llama-bench` pp5064 / tg128; data from [benchmark-results.csv](data/benchmark-results.csv).

| Metric | 3060 card | 395 host | 3060 + 395 pair | vs 3060 | vs 395 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill (tok/s) | 1589.00 | 970.00 | **2129.69** | **+34.0%** | **+119.6%** |
| Decode (tok/s) | 43.87 | 31.27 | **50.73** | **+15.6%** | **+62.2%** |

What it verifies: both devices are genuinely working inside the dense region, and the pair beats the fastest single card present. This is the core Dense Acceleration evidence in the repository.

### 27B-SPARK-01 · Qwen3.8-27B · Q4_K_M · RTX 3080 20GB + DGX Spark GB10

Local measurement on the RTX 3080 20GB + DGX Spark GB10 route, listed on the D2 coverage map. Model Qwen3.8-27B, weight quantization Q4_K_M, KV cache q4_0. "Highest" means the working profile confirmed after this search, not a global optimum. Pair scores are combination scores, not 3080-only. Data from [qwen27b-spark-3080-profiles.csv](data/qwen27b-spark-3080-profiles.csv). Record: [qwen3.8-27b-spark-3080-profiles.md](results/qwen3.8-27b-spark-3080-profiles.md).

The three confirmed comparison tables are at the top of this page (Prefill-confirmed 8K/128 no speculation; Decode-first DFlash2 2K/128; Decode-first DFlash2 8K/128). Speculation settings on the Decode-confirmed control were tuned on the 3080 standalone and are not a one-variable change. A later live retest of the Prefill-confirmed profile, three repeats at 8K, is 1601.05 / 17.41. Do not quote 1700.

**Throughput, RTX 3080 20GB + Spark balanced C1–C6**

Speeds below are in tok/s. Prefill comes from separate Prefill waves; Decode and end-to-end output come from complete-request waves generating 256 tokens. The two wave types are summarized by concurrency tier. See the profile record for the timing definitions. No standalone C1–C6 control — no pair-gain column.

| C | Aggregate Prefill (tok/s) | Aggregate Decode (tok/s) | End-to-end output (tok/s) |
| --- | ---: | ---: | ---: |
| C1 | 1097.40 | 47.69 | 19.91 |
| C2 | 1094.21 | 31.18 | 19.49 |
| C3 | 1089.37 | 28.04 | 20.47 |
| C4 | 1086.44 | 24.90 | 19.86 |
| C5 | 1087.57 | 24.77 | 20.53 |
| C6 | 1088.06 | 25.55 | 21.62 |

**Latency, RTX 3080 20GB + Spark balanced C1–C6**

| C | TTFT p95 (s) | Batch time (s) |
| --- | ---: | ---: |
| C1 | 7.489 | 12.857 |
| C2 | 19.145 | 26.273 |
| C3 | 28.990 | 37.524 |
| C4 | 38.932 | 51.564 |
| C5 | 48.471 | 62.336 |
| C6 | 58.317 | 71.048 |

36 official waves, 126/126 official requests. What it verifies: pair Prefill at the confirmed Prefill profile is **+44.03%** versus this 3080 standalone. It does not claim a win over every standalone device, and it does not claim a C1–C6 serving gain.

**It runs even when it does not fit.** 27B-LONG-01 is layer-split loading: a dense model split by layer across two devices, to solve "does not fit". It is not evidence of overlapping micro-batch pipelining.

### 27B-LONG-01 · Qwen3.8-27B · UD-IQ3_XXS · model split across layers

Accelerator RTX 3060 12GB; model Qwen3.8-27B, weight quantization UD-IQ3_XXS; pp4096 / pp65536 / pp98304 / tg64, all in tok/s; data from [qwen27b-local-results.csv](data/qwen27b-local-results.csv). The 3060 alone cannot hold the whole 27B, which is exactly why the model is split across layers. llama-bench here; not a serving end-to-end race against 27B-PD-01.

| Metric | 3060 card | 395 host | 3060 + 395 pair | vs 395 |
| --- | --- | ---: | ---: | ---: |
| pp4096 (tok/s) | cannot hold | 313.28 | **658.52** | **+110.2%** |
| pp65536 (tok/s) | cannot hold | 136.69 | **319.10** | **+133.4%** |
| pp98304 (tok/s) | cannot hold | timed out at 900 s | **225.10** | timeout → finished (no %) |
| tg64 (tok/s) | cannot hold | 18.26 | **19.57** | **+7.2%** |

What it verifies: when the small card cannot hold the model, the layered split finishes the 98K prompt that the 395 alone could not finish, and at 4K and 64K its Prefill runs more than twice as fast as the 395 alone.

**Phase-separated PD.** 9B-PD-01, 27B-PD-01, ORNITH-PD-01, and ORNITH-PD-02 are phase-separated PD: the two stages still run one after the other.

### 9B-PD-01 · Ornith 9B · Q6_K · independent PD

Accelerator RTX 3060 12GB; model Ornith 9B, weight quantization Q6_K, serving, 5064 in / 128 out; data from [benchmark-results.csv](data/benchmark-results.csv). Host baseline is 395 **serving** (861.55 / 30.24), not the llama-bench 970.00 / 31.27 used by 9B-PIPE-01.

| Metric | 395 host (serving) | 3060 Prefill + 395 Decode | vs 395 serving |
| --- | ---: | ---: | ---: |
| TTFT | 5.879 s | **3.496 s** | **-40.5%** |
| Prefill (tok/s) | 861.55 | **1452.29** | **+68.6%** |
| Decode (tok/s) | 30.24 | **30.28** | **+0.1%** |

What it verifies: the state computed on the CUDA side hands over in one piece to the Vulkan side for Decode, the first token comes sooner, and Decode holds. The two phases still run one after the other, so this is phase separation, a different route from Dense Acceleration.

### 27B-PD-01 · Qwen3.8-27B · Q4_K_M · independent PD (serving)

Accelerator RTX 3080 20GB; model Qwen3.8-27B, weight quantization Q4_K_M, KV cache q4_0; all six concurrency tiers C1–C6 passed, tier C1 shown; data from [qwen27b-local-results.csv](data/qwen27b-local-results.csv). Host baseline is 395 serving C1 under the v1.0 method (207.2 tok/s). The 3080 llama-bench raw (pp1024 1228.53, pp4096 1203.06, tg64 33.08) is a **different method** from this serving end-to-end; pair Prefill 1000.6 is 82% of that raw ceiling, not a same-method race.

| Metric | 395 host (serving, v1.0) | 3080 Prefill + 395 Decode, C1 | vs 395 serving |
| --- | ---: | ---: | ---: |
| TTFT | 4825 ms | **1073 ms** | **-77.8%** |
| Prefill (tok/s) | 207.2 | **1000.6** | **+382.9%** (4.83×) |
| Decode (tok/s) | 36.33 | **38.75** | **+6.7%** |

What it verifies: phase separation works while serving, Prefill does not fall off as concurrency rises, and Decode is unharmed. It verifies that the phases can be separated, not that both devices compute the same phase at once.

### ORNITH-PD-01 · Ornith-1.5-35B-A3B · IQ4_XS · MoE PD stress test

The RTX 3080 20GB takes all Prefill and the AI Max+ 395 all Decode; main model Ornith-1.5-35B-A3B with IQ4_XS weight quantization; draft head Qwen3.6-35B-A3B-DFlash with Q4_K_M weight quantization; data from [ornith35a3b-local-results.csv](data/ornith35a3b-local-results.csv). No matched single-host speed control — lifts below are C1 → C6 on the same pair, not pair vs 395.

| Metric | C1 (1 concurrent stream) | C6 (6 concurrent streams) | Change |
| --- | ---: | ---: | ---: |
| 3080 Prefill aggregate, 1000 input tokens (tok/s) | 4017.46 | 3943.88 | **-1.8%** |
| 3080 Prefill aggregate, 100K input (tok/s) | 2895.53 | 2793.24 | **-3.5%** |
| 395 Decode aggregate, 100K input (tok/s) | 23.33 | 148.20 | 6.35× |

The same stress run covered two workloads: 1000 in / 128 out, and 100000 in / 128 out; each workload ran 1 to 6 concurrent streams, 1+2+3+4+5+6 = 21 requests, 42/42 succeeded in total, `route=pd`, `n_reuse=0`. The 1000-input tier did not separately record the 395 Decode rate, so the table only has Decode for the 100K tier. What it verifies: MoE PD runs stably at 100K context under 1 to 6 concurrent streams, with Prefill attributed to the 3080 and Decode to the 395.

### ORNITH-PD-02 · Ornith-1.5-35B-A3B · IQ4_XS · PD with a fused DFlash draft head

The same model on the same pair of devices, with two additions on top of ORNITH-PD-01's independent PD: Decode runs fused DFlash speculative decode (`--spec-type draft-dflash`, draft length 6), and the six slots share one unified KV pool (`--kv-unified`). Main model Ornith-1.5-35B-A3B with IQ4_XS weight quantization; draft head Qwen3.6-35B-A3B-DFlash with Q4_K_M weight quantization; KV cache q4_0; workload 1000 in / 128 out, single stream; data from [ornith35a3b-local-results.csv](data/ornith35a3b-local-results.csv). No matched single-host speed control.

| Configuration | Prefill (tok/s) | Single-stream Decode (tok/s) | Draft acceptance |
| --- | ---: | ---: | ---: |
| Fused recipe, Prefill batch 4096 | **4173.47** | **114.86** | 93.86% |
| Fused recipe, batch raised to 8196, context 128K | **4123.15** | **114.42** | not recorded |
| Same recipe, a prompt the draft head could not predict | 3665.3 | 37.2 | 9.4% |

What it verifies: this 3080 + 395 pair measured **4173.47** Prefill and **114.86** single-stream Decode. A different prompt produced 37.2 Decode; the 3.09-fold difference shows sensitivity to the input and draft acceptance, not a same-prompt speedup from enabling the draft head. Draft acceptance on the main row is **107/114 (93.86%)**. [Record](results/ornith-1.5-35b-a3b-fused-dflash-pd.md)

**Capacity and serving tiers.** 27B-KV-01 is a remote KV pool with two decode routes; FLASH-SPLIT-01 is a single-server split across both devices. Neither has a matched latest standalone speed control for a pair-vs-host claim.

### 27B-KV-01 · Qwen3.8-27B · Q4_K_M · Remote KV pool with two decode routes

Accelerator RTX 3080 20GB; model Qwen3.8-27B, weight quantization Q4_K_M, KV cache q4_0; data from [qwen27b-local-results.csv](data/qwen27b-local-results.csv).

| Configuration | 3080 Prefill (tok/s) | Aggregate Decode · C1 (tok/s) | Aggregate Decode · C6 (tok/s) | C1 → C6 |
| --- | --- | ---: | ---: | ---: |
| Configuration C · 395 decodes | 1194.4–1210.6 | 33.55 | 63.84 | **+90.3%** |
| Configuration D · 3080 decodes | 1077–1090 | 63.2 | 116.3 | **+84.0%** |

1M context per stream. Configuration C: the 395 decodes; configuration D: the 3080 decodes. On both routes the 395 never runs Prefill and the dense weight compute always stays on the 3080. What it verifies: take C and let the 395 decode when Prefill is the constraint; take D and let the 3080 decode when total Decode throughput is the constraint. This is a capacity and serving route, filed apart from Dense Acceleration.

### FLASH-SPLIT-01 · Qwen3.8-Flash · Q4 · one server split across both devices

A single llama-server using the RTX 3080 20GB and the AI Max+ 395 together; model Qwen3.8-Flash, weight quantization Q4, KV cache q4_0; tensor split 0.38 / 0.62, ubatch 1024 / batch 4096, 6 slots at 131072 context; 3080 VRAM peaked at 19129 MiB; data from [qwen38flash-q4-local-results.csv](data/qwen38flash-q4-local-results.csv). No standalone control — lifts are C1 → C4 on this pair.

| Metric | C1 (tok/s) | C4 best tier (tok/s) | C1 → C4 |
| --- | ---: | ---: | ---: |
| Prefill | 569.892 | 633.685 | **+11.2%** |
| Aggregate Decode | 35.204 | 71.185 | **+102.2%** |
| Total throughput | 213.581 | 338.270 | **+58.4%** |

C1–C6 aggregate Prefill ran 569.892–633.685 tok/s and aggregate Decode 35.204–71.185 tok/s. 21/21 scored requests succeeded on a workload of about 2077 in / 256 out. What it verifies: the best tier for this configuration is C4, and C5 and C6 no longer rise. It is an operating point, and a different workload must be measured again.

**Audit and external reference.** 27B-DRAFT-AUDIT-01 is a data audit; EXT-DGX-01 is an external reference, background only. Local Spark Q4_K_M rows above are not merged with those NVFP4 community figures.

### 27B-DRAFT-AUDIT-01 · Qwen3.8-27B · Q4_K_M · speculative-decode audit

Model Qwen3.8-27B, weight quantization Q4_K_M, KV cache q4_0; a data audit run on the AI Max+ 395; data from [qwen27b-local-results.csv](data/qwen27b-local-results.csv).

| Text type | Decode (tok/s) | Acceptance |
| --- | --- | --- |
| Repetitive text | 35.0–38.5 | 100% |
| Natural language, C1 | 12.1 | 17.7% |

What it verifies: repetitive text and natural language are different workloads. Speculative Decode is sensitive to the input, so a repetitive-text high score does not represent natural-language performance.

### EXT-DGX-01 · Qwen3.5 9B / TQ3_4S; Qwen3.8-27B / NVFP4 · DGX Spark external reference

This entry contains two external workloads: Qwen3.5 9B with TQ3_4S weight quantization, and Qwen3.8-27B with NVFP4 weights and an FP8 KV cache. Public figures are about 1000 tok/s Prefill, 25–30 tok/s single-stream Decode, and 107 tok/s aggregate Decode, C1–C6. These are public results from someone else's machine, kept as background and never ranked against local data, including the local 27B-SPARK-01 Q4_K_M profiles. [Record](results/dgx-spark-community-control.md)

<details>
<summary>Number notes: why the same machine has several different figures</summary>

- The 395 has two 9B figures: the `llama-bench` figure (970.00 / 31.27) is the control for 9B-PIPE-01 and the serving figure (861.55 / 30.24) is the control for 9B-PD-01.
- The 395 also has three Prefill figures at the 27B tier. **207.2** is the C1 solo result under the v1.0 serving method, where every prompt also copied out a 524 MiB recurrent-state checkpoint and the Vulkan read-back took about 0.8 s; it is the control for the 1000.6 of 27B-PD-01. **307.1** is the C1 solo result on the same machines after that checkpoint copy was switched off (the v1.1 method); it is kept as the historical control in the configuration C table of the 27B-KV-01 record. **313.28** is `llama-bench` pp4096 on the IQ3 quantization and is the control for 27B-LONG-01. 207.2 is not a typo for 1207.2.
- The 3080 Prefill chain: 683.2 (per-ubatch RPC sync) → 1000.6 (direct CUDA, +46%) → 1210.6 (checkpoint copy off, see 27B-KV-01 configuration C, 98.5% of the raw ceiling 1228.53). The 1000.6 of 27B-PD-01 is 82% of raw compute; serving Prefill holds 1000–1015 tok/s as concurrency rises; KV transfer takes 68–76 ms (the serving record also states 71 ms). After both sides rose, the pair stays around 4× the 395 alone.
- At the 27B tier on the 395-host line, any Prefill above 1200 belongs to the RTX 3080 side (raw 1228.53, serving 1194.4–1210.6); the 395 alone runs a dense 27B model at 200–320 Prefill, and even a 9B model at only 861.55–970.00. The 1603.20 Prefill of 27B-SPARK-01 is a 3080 + Spark **pair** score, not a 3080-only figure; the matched 3080 standalone at that 8K no-speculation load is 1113.13.
- Configuration D reads 1090 / 1081 / 1080 / 1077 / 1082 / 1082 tok/s from C1 to C6, and the aggregate figures from the same run fall from 1079 to 1016 tok/s. The VRAM and compute cost of configuration D: the draft head weights occupy 1080 MiB and the verification batch needs roughly 500 MiB more of compute buffer, so at ctx8192 ubatch has to drop from 1024 to 512 and the slot count from 2 to 1, and the per-step verification matmul is real work (+21 ms on a 4-token batch, +49 ms on an 8-token batch). Prefill therefore falls from 1210.6 to 1077–1090, about ten percent lower.
- In configuration C the 3080 still keeps 2 slots, and the 395 runs a DFlash head at 38.75 tok/s single-stream while holding the full KV pool. Measured single-stream on the 3080 with the head: 42.7 tok/s on natural language and 67.4 tok/s on code, 2.2–2.3 times the 395 running the same head, which lifts aggregate Decode from 63.84 to 116.3.
- The four fused-pipeline checkpoints climbed Prefill **1865.08 → 1893.87 → 1999.51 → 2129.69 tok/s**; the **37.16 tok/s** decode belongs only to the 1999.51 checkpoint, not the final 50.73.
- The v1.0/v1.1 labels in the experiment tables are historical serving-method labels, not the current public milestone versions; those experiments now belong to v1.2/v1.3, respectively.
- ORNITH-PD-02: the 3080 held 18661/20480 MiB; the 395 Vulkan side about 22678/65536 MiB. A separate performance gate in the same round reached only 3785/44 because acceptance on that prompt was low, not because a parameter change was at fault. All three endpoints answered HTTP 200 with no OOM or crash after start-up. The fused recipe's 4173.47 sits 3.9% above ORNITH-PD-01's C1 4017.46. ORNITH-PD-01 did not record a single-stream Decode figure; the 395 pure-Decode numbers published for its 100K stage are six-tier aggregates (C1 23.33 to C6 148.20), which is not the same quantity as the single stream here.

</details>

## Version timeline v1.0 → v1.6

Seven releases map onto seven experiments that have data. 27B-SPARK-01 is a 2026-09-11 data addendum on v1.6, not an eighth public version.

| Release | Experiment | One-line conclusion |
| --- | --- | --- |
| v1.0 | 9B-PD-01 | The 3060 does Prefill and hands state to the 395 for Decode. Setup vs 395 alone: first token 3.496 s vs 5.879 s, Prefill 1452.29 vs 861.55, Decode 30.28 vs 30.24 |
| **v1.1** | 9B-PIPE-01, 27B-LONG-01, EXT-DGX-01 | 3060 + 395 computing the same stage at once, 9B Dense Acceleration works: Setup Prefill four checkpoints 1865.08 → 1893.87 → 1999.51 → 2129.69, final Decode 50.73 (37.16 belongs only to the 1999.51 checkpoint). 27B-LONG-01 layer-split vs 395 alone: pp4096 658.52 vs 313.28, pp65536 319.10 vs 136.69, pp98304 from a 900 s timeout to 225.10 |
| v1.2 | 27B-PD-01 | 3080 Prefill and 395 Decode works while serving. 3080 Prefill rose from 683.2 (per-ubatch RPC sync) to 1000.6 (direct CUDA), holding 1000–1015 from 1 to 6 concurrent streams; C1 TTFT Setup 1073 ms vs 395 alone 4825 ms. 207.2 is the measured v1.0-method 395-alone Prefill |
| v1.3 | 27B-KV-01, 27B-DRAFT-AUDIT-01 | With the checkpoint copy off, 3080 serving Prefill 1000.6 → 1210.6 (98.5% of raw 1228.53), 395-alone Prefill 207.2 → 307.1. Remote KV pool, two routes: configuration C, the 395 decodes, 3080 Prefill 1194.4–1210.6, aggregate Decode 1 stream 33.55 → 6 streams 63.84; configuration D, the 3080 decodes, 3080 Prefill 1077–1090, aggregate Decode 1 stream 63.2 → 6 streams 116.3. Audit: on the 395, natural-language C1 Decode 12.1, draft acceptance 17.7% |
| v1.4 | ORNITH-PD-01 | MoE stress test with 3080 doing all Prefill and 395 all Decode; two workloads × six concurrency tiers, 42/42 requests. 1000 input tokens: 3080 Prefill aggregate 1 stream 4017.46 → 6 streams 3943.88; 100K input: 2895.53 → 2793.24; 395 Decode aggregate (100K tier) 1 stream 23.33 → 6 streams 148.20 |
| v1.5 | FLASH-SPLIT-01 | Single-server split (3080 at 0.38, 395 at 0.62), 21/21 scored requests succeeded. Best tier is 4 streams (C4): Prefill 633.685, aggregate Decode 71.185, total throughput 338.270; 1 to 6 streams Prefill 569.892–633.685 |
| **v1.6** | ORNITH-PD-02 | 3080 Prefill 4173.47, 395 with DFlash draft single-stream Decode 114.86, draft acceptance 107/114 (93.86%). Decode follows acceptance: at 9.4% only 3665.3 / 37.2 |
| 2026-09-11 addendum (still v1.6) | 27B-SPARK-01 | RTX 3080 20GB + DGX Spark GB10, Qwen3.8-27B Q4_K_M. Prefill-first 8K/128 no speculation: pair 1603.20 / 17.62 vs 3080 standalone 1113.13 / 33.36 (**+44.03%**). Decode-first DFlash2: 2K 1153.95 / 63.97, 8K 1124.32 / 49.20. Balanced DFlash2 C1–C6 126/126. Not a new version. |
| 2026-09-14 addendum (still v1.6) | FLASH-SPARK-01 | Qwen3.8-Flash-Next NVFP4, complete 6000D + Spark pair; capacity 8K Prefill 8157.74, C6 output 414.90; specially proportioned PP2 8696.94 / 284.56; each 63/63. |

Version numbers are experiment milestones, not a count of documentation edits; how they map onto older publication numbers is in [VERSION_HISTORY.md](VERSION_HISTORY.md).

27B-C and 27B-D are two configurations of the single experiment 27B-KV-01, not two experiments; the natural-language run on the 395 belongs to 27B-DRAFT-AUDIT-01; EXT-DGX-01 remains someone else's public Spark measurement, kept as background; 27B-SPARK-01 is the local 3080 + Spark Q4_K_M measurement.

## How to read the data

What conclusion a figure is allowed to support.

- **Runs**: the request completes, the state hands over, and every metric can be credited to a device. 27B-KV-01, ORNITH-PD-01, ORNITH-PD-02, FLASH-SPLIT-01, and 27B-SPARK-01 belong here, all verified.
- **Faster**: model, quantization, workload, and metrics all match, and a single-card or single-host control exists. 9B-PIPE-01, 9B-PD-01, 27B-LONG-01, and 27B-PD-01 meet this bar, and their gains are in the tables above. 27B-SPARK-01 meets it only for Prefill versus this 3080 standalone at the confirmed Prefill profile.
- **Fits and serves**: the workload completes with memory and stability data. That is how 27B-KV-01, FLASH-SPLIT-01, and the 27B-SPARK-01 balanced profile are written.
- **Remote KV is a capacity route**: a configuration where the 395 only acts as a remote KV pool and never runs dense Prefill compute verifies capacity, with Decode ownership described by the two routes in 27B-KV-01, and is filed apart from Dense Acceleration.
- **A speculative-decode point test is not interchangeable with a random-seed stress test**: 27B-DRAFT-AUDIT-01 sets a rule and claims no gain.
- **External references are background, and unlike conditions are not ranked**: EXT-DGX-01 is someone else's public measurement, not a local control; data that differ in model, quantization, engine, prompt, or connection are never joined into one ranking table. A release number is not an experiment ID and not a data source. Every figure must say whether it came from the RTX 3060, the RTX 3080, the 395, or the 3080 + Spark pair.

**September 20 addendum: DS41-6GPU-01 V8 seq32.** Deployment V1–V8 is a separate evolution line; the public research release remains v1.6. [Evolution and controls](results/deepseek-v4.1-flash-six-gpu-v1-v7.md).

## Roadmap

Next: align six-GPU/H20 workload, speculation and timing, and add repeated V8 long-duration runs and cold-restore validation.

The controls that are still missing.

| Stage | Question raised by current results | Plan and completion criteria |
| --- | --- | --- |
| **Matched controls and remaining MoE cells** | Cell D1 already has both the single-card and the single-host control at 9B on the 3060; the other cells need their controls filled in under one workload standard, and two MoE cells have not started. | 1. Re-run the RTX 3080 under the same 9B Q6_K conditions. 2. Add matched single-card controls on the 3060 and 3080 for the 27B and MoE cells, and a same-round "3080 without remote KV" control for 27B-KV-01. 3. Run the full experiments for M1 (MoE, fits easily) and M3 (MoE, does not fit). 4. Carry one-to-one Dense Acceleration to more large-memory hosts and more small-VRAM cards. Done when the dense region lines up, the Prefill and Decode gains hold, and scheduling is stable. |
| **Spark pair follow-ups** | Measured versus still missing on RTX 3080 20GB + DGX Spark GB10. | **Measured:** 27B-SPARK-01 three working profiles versus this 3080 standalone microbenchmark (Prefill-first, no speculation; Decode-first DFlash2 at 2K and 8K; balanced DFlash2 C1–C6). **Not yet measured:** Spark standalone at the same model, quantization, and load; 3080 standalone balanced C1–C6; unified speculation settings on the pair versus the control; more models on this pair. |
| **Compute and memory allocation** | Derive candidates from capacity and stage timing, then validate. | FLASH-SPARK-01 tests capacity balancing against special layer splitting; calibrate the method across models and accelerators, considering Prefill, Decode, concurrency, context and output together. |
| **One accelerator to many hosts** | Once one-to-one is stable, can one accelerator serve several large-memory hosts at once? | Study one-to-many scheduling, resource isolation, fair sharing, failure recovery, and the scaling limit. Done when the gain reproduces as hosts are added and the per-host slowdown stays acceptable. |

## Detailed reports and data

**New DS41-6GPU-01:** [V1–V8 and system comparisons](results/deepseek-v4.1-flash-six-gpu-v1-v7.md) · [CSV](data/deepseek-v4.1-flash-six-gpu-v1-v7.csv) · [Evidence JSON](data/deepseek-v4.1-flash-six-gpu-v1-v7-evidence.json).

This page quotes only the few key figures per experiment; the complete data rows, metric definitions, and field notes are in the records and CSV files below; use the matching CSV for your own calculations, and do not combine data from different experiment IDs unless the record states that a comparable control exists.

| ID | Model · weight quantization · accelerator | Question | Record | CSV |
| --- | --- | --- | --- | --- |
| 9B-PD-01 | Ornith 9B · Q6_K · RTX 3060 12GB | Can CUDA Prefill hand its state to Vulkan Decode? | [v1.0 independent PD](results/v1.0-independent-pd.md) | [CSV](data/benchmark-results.csv) |
| 9B-PIPE-01 | Ornith 9B · Q6_K · RTX 3060 12GB | Can both devices compute one model together through an asynchronous layered pipeline? | [v2.4 fused layer pipeline](results/v2.4-fused-layer-pipeline.md) | [CSV](data/benchmark-results.csv) |
| 27B-LONG-01 · 27B-PD-01 · 27B-KV-01 · 27B-DRAFT-AUDIT-01 | Qwen3.8-27B · UD-IQ3_XXS and Q4_K_M · RTX 3060 / RTX 3080 | The 27B layer split, PD while serving, remote KV, and the speculative-decode audit | [Qwen3.8-27B two-machine PD](results/qwen3.8-27b-dual-machine-pd.md) | [CSV](data/qwen27b-local-results.csv) |
| ORNITH-PD-01 | Ornith-1.5-35B-A3B · IQ4_XS · RTX 3080 20GB | Can an MoE model keep Prefill and Decode attributable while surviving 100K stress from C1 to C6? | [Ornith two-machine PD](results/ornith-1.5-35b-a3b-dual-machine-pd.md) | [CSV](data/ornith35a3b-local-results.csv) |
| ORNITH-PD-02 | Ornith-1.5-35B-A3B · IQ4_XS · RTX 3080 20GB | With a fused draft head and a unified KV pool on top of independent PD, do Prefill and single-stream Decode rise together? | [Ornith fused-draft PD](results/ornith-1.5-35b-a3b-fused-dflash-pd.md) | [CSV](data/ornith35a3b-local-results.csv) |
| FLASH-SPLIT-01 | Qwen3.8-Flash · Q4 · RTX 3080 20GB | With one server split across CUDA and Vulkan, where does throughput level off? | [Qwen3.8-Flash Q4 layer split](results/qwen3.8-flash-q4-layer-split.md) | [CSV](data/qwen38flash-q4-local-results.csv) |
| 27B-SPARK-01 | Qwen3.8-27B · Q4_K_M · RTX 3080 20GB + DGX Spark GB10 | Which Prefill, Decode, and balanced serving profiles does this pair sustain versus the 3080 standalone? | [Qwen3.8-27B Spark + 3080 profiles](results/qwen3.8-27b-spark-3080-profiles.md) | [CSV](data/qwen27b-spark-3080-profiles.csv) |
| FLASH-SPARK-01 | Qwen3.8-Flash-Next · NVFP4 · RTX 6000D + DGX Spark | How do capacity balancing and special layer splitting affect Prefill and generation? | [Complete Flash pair experiment](results/qwen3.8-flash-next-spark-6000d.md) | [CSV](data/qwen3.8-flash-next-spark-6000d.csv) |
| EXT-DGX-01 | Qwen3.5 9B · TQ3_4S and Qwen3.8-27B · NVFP4 · external DGX Spark | DGX Spark public figures, background only | [DGX Spark community control](results/dgx-spark-community-control.md) | [CSV](data/dgx-spark-community-controls.csv) |

The mapping from experiment IDs to legacy labels is in [data/experiment-index.csv](data/experiment-index.csv); all records are under [results/](results/). The [changelog](CHANGELOG.md) records what each public experiment version measured. Version mapping: [VERSION_HISTORY.md](VERSION_HISTORY.md).


## Qwen3.8 Flash-Next V2：RTX 3080 + DGX Spark 异构方案 · 2026-10-06

公开可复现包：[qwen38-flash-spark-3080](qwen38-flash-spark-3080/)。3080 承担 NVFP4 dense/prefill 与 FP8 KV，DGX Spark 承担 MoE 冷专家、PLE/KV worker；启动顺序是先 worker，再 engine，模型权重、hot/cold pack、PLE 表和 role 镜像由使用者挂载，镜像不含 510 GB 官方权重。

V2 metrics: DGX Spark performs Prefill alone; Spark + RTX 3080 joint Decode reports 242.37 tok/s aggregate (Spark solo 107.60) and 62.00 tok/s single stream (Spark solo 22.30). The Decode figures were supplied on 2026-10-06; raw logs were not attached.

~~~bash
docker pull ghcr.io/soulmate-halo/heterogeneous-gpu-pd-lab/qwen38-flash-spark-3080:latest
python qwen38-flash-spark-3080/verify_bundle.py
~~~
