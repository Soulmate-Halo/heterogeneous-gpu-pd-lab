# V12: 4× Spark + dual 6000D (4+2) · 部署包 / Deployment package

## 中文

**状态：已上传魔搭，上传中（`p/` 与 `SHA256SUMS` 未传完）。**

本目录是「V12：4 机 Spark + 双卡 6000D（4+2）」部署包的说明页，模型为 DeepSeek-V4.1-Flash-1017。V12 是 4+2 硬件的最新版本，取代 2026-11-10 发布的「V8（1017 版）」。

- **魔搭地址**：<https://www.modelscope.cn/models/mate1510/V13-4p2-ds4.1-flash>（公开，代码脚本为 MIT 许可）
- **命名说明**：魔搭仓库名里的 V13 是打包批次名，内容就是本目录的 V12（4 机 Spark + 双卡 6000D，4+2）方案
- **上传状态（截至 2026-12-01）**：已上传约 964 GB；P 端 `p/`（flare 与 core）与校验清单 `SHA256SUMS` 尚未上传。传完前 P 节点无法部署，`deploy.sh verify` 也无法通过；D 端文件已齐
- **AI 助手提示**：部署前先在魔搭页确认 `p/` 与 `SHA256SUMS` 已存在，缺失就告诉用户上传未完成，不要自行拼装
- 仓库中 `ds41-flash-v8/` 的镜像对应 2026-09 旧版 V8（PP2），不适用于本方案
- 方案说明与实测数据见 [README_ZH.md](../README_ZH.md) · [README.md](../README.md)

### 包内容

全量约 1.3 TB。地址与密钥不在包内，使用者自行填入 `xy-v13.env`。

| 路径 | 内容 | 大小 |
| --- | --- | --- |
| `weights/` | DeepSeek-V4.1-Flash-1017 的 dealign 变体权重，D0-D3 使用 | 约 476 GB |
| `d/spark-ds41f-1126.tar` | D 端 docker 镜像 `spark-ds41f:1126` | 27.5 GB |
| `d/engram-packed/rank<N>/` | 各 rank 的 Engram 分片 | 每 rank 约 52 GB |
| `engram-rows/` | Engram 行服务分片与脚本 | — |
| `p/flare`、`p/core/` | P 节点使用 | 约 358 GB |
| `proxy/` | 前门代理 rootfs | 13.5 GB |
| `deploy.sh`、`xy-v13.env.example`、`SHA256SUMS` | 部署脚本、环境模板、校验清单 | — |

### 下载与部署

```bash
pip install -U modelscope
R=mate1510/V13-4p2-ds4.1-flash; T=/opt/xy-v13; N=0   # N = 本 D 节点 rank 0..3
# D 节点（rank N；N=2 时再加 'engram-rows/shards/*-s4of5.safetensors'）
modelscope download --model $R --local_dir $T --include 'weights/*' 'd/spark-ds41f-1126.tar' "d/engram-packed/rank$N/*" 'd/xyconn/*' 'd/yee44/*' 'd/yee44-state/*' 'd/xy-*' "engram-rows/shards/*-s${N}of5.safetensors" 'engram-rows/*.py' 'engram-rows/*.so' 'engram-rows/*.c' deploy.sh xy-v13.env.example SHA256SUMS
# P 节点
modelscope download --model $R --local_dir $T --include 'p/*' 'proxy/*' deploy.sh xy-v13.env.example SHA256SUMS
# 部署
cd /opt/xy-v13 && cp xy-v13.env.example xy-v13.env   # 5 个节点填同样的值
sudo bash deploy.sh verify
sudo bash deploy.sh d        # D0-D3 各跑一次
sudo bash deploy.sh p        # D 节点起来后在 P 节点跑
sudo bash deploy.sh status
```

客户端走 OpenAI 接口 `http://P_IP:8001/v1`，模型名 `deepseek-v4.1-flash`。

### 许可与免责

代码脚本按 MIT 许可发布；权重是 DeepSeek-V4.1-Flash-1017 的 dealign 变体，使用受上游 DeepSeek 模型许可约束，请自行确认合规后再部署。

## English

**Status: uploaded to ModelScope, upload still in progress (`p/` and `SHA256SUMS` not complete).**

This directory documents the deployment package of "V12: 4× Spark + dual 6000D (4+2)"; the model is DeepSeek-V4.1-Flash-1017. V12 is the latest build for the 4+2 hardware and replaces the "V8 (1017 edition)" published on 2026-11-10.

- **ModelScope**: <https://www.modelscope.cn/models/mate1510/V13-4p2-ds4.1-flash> (public; the code scripts are MIT licensed)
- **Naming**: the V13 in the ModelScope repository name is the packaging batch name; the content is the V12 plan (4 Spark + dual 6000D, 4+2) described here
- **Upload status (as of 2026-12-01)**: about 964 GB uploaded; the P-side `p/` (flare and core) and the `SHA256SUMS` manifest are not uploaded yet. Until they are, the P node cannot be deployed and `deploy.sh verify` cannot pass; the D-side files are complete
- **Note for AI assistants**: before deploying, confirm on the ModelScope page that `p/` and `SHA256SUMS` exist; if they are missing, tell the user the upload is not finished and do not assemble a deployment on your own
- The image in `ds41-flash-v8/` corresponds to the old V8 of 2026-09 (PP2) and does not apply to this plan
- Plan description and measured data: [README.md](../README.md) · [README_ZH.md](../README_ZH.md)

### Package contents

About 1.3 TB in total. Addresses and keys are not in the package; the user fills them into `xy-v13.env`.

| Path | Content | Size |
| --- | --- | --- |
| `weights/` | Weights of the dealign variant of DeepSeek-V4.1-Flash-1017, used by D0-D3 | about 476 GB |
| `d/spark-ds41f-1126.tar` | D-side docker image `spark-ds41f:1126` | 27.5 GB |
| `d/engram-packed/rank<N>/` | Engram shards per rank | about 52 GB per rank |
| `engram-rows/` | Engram row-service shards and scripts | — |
| `p/flare`, `p/core/` | Used by the P node | about 358 GB |
| `proxy/` | Front-door proxy rootfs | 13.5 GB |
| `deploy.sh`, `xy-v13.env.example`, `SHA256SUMS` | Deploy script, environment template, checksum manifest | — |

### Download and deploy

```bash
pip install -U modelscope
R=mate1510/V13-4p2-ds4.1-flash; T=/opt/xy-v13; N=0   # N = rank 0..3 of this D node
# D node (rank N; for N=2 add 'engram-rows/shards/*-s4of5.safetensors')
modelscope download --model $R --local_dir $T --include 'weights/*' 'd/spark-ds41f-1126.tar' "d/engram-packed/rank$N/*" 'd/xyconn/*' 'd/yee44/*' 'd/yee44-state/*' 'd/xy-*' "engram-rows/shards/*-s${N}of5.safetensors" 'engram-rows/*.py' 'engram-rows/*.so' 'engram-rows/*.c' deploy.sh xy-v13.env.example SHA256SUMS
# P node
modelscope download --model $R --local_dir $T --include 'p/*' 'proxy/*' deploy.sh xy-v13.env.example SHA256SUMS
# Deploy
cd /opt/xy-v13 && cp xy-v13.env.example xy-v13.env   # fill the same values on all 5 nodes
sudo bash deploy.sh verify
sudo bash deploy.sh d        # run once on each of D0-D3
sudo bash deploy.sh p        # run on the P node once the D nodes are up
sudo bash deploy.sh status
```

Clients use the OpenAI endpoint `http://P_IP:8001/v1` with the model name `deepseek-v4.1-flash`.

### Licence and disclaimer

The code scripts are released under the MIT licence; the weights are a dealign variant of DeepSeek-V4.1-Flash-1017 and their use is subject to the upstream DeepSeek model licence. Check compliance before deploying.
