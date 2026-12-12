# Qwen3.8-27B 私有化部署（llama.cpp + GPU）

在单张 24GB 显存的 GPU 上，用 llama.cpp 把 Qwen3.8-27B 部署成 OpenAI 兼容服务，
完整跑通并产出可量化的性能数据。

**以下数字全部来自 RTX 4090D 24G 实机测量**，原始记录存档在 `artifacts/bench_results.csv`：

| 指标 | 数值 |
|---|---|
| 生成速度 | 52.7 t/s（无 MTP）／ **83.7–86.1 t/s**（MTP depth=2，**1.63×**） |
| MTP 投机接受率 | **81.25%**（13/16） |
| 显存占用 | 21.2 / 24 GB |
| 上下文上限 | 64K（128K 报 OOM） |
| 模型加载 | 5.7 秒 |
| 长上下文代价 | 48K prompt 时 decode 降至 43.2 t/s（-17.9%） |

## 最短路径

```bash
# 在 GPU 实例上按顺序执行
S=skills/qwen3.8-27b-llamacpp-deploy/scripts
bash $S/step0_env_check.sh                        # 环境检查（glibc / CUDA / 磁盘）
bash $S/step1_install_llamacpp.sh cuda-12.8       # 预编译包；glibc<2.38 见「源码编译」
bash $S/step2_download_model.sh                   # 15.43 GiB，默认 ModelScope
bash $S/start_server_mtp.sh 2 65536               # MTP + 64K 单槽
bash $S/step4_verify.sh                           # 验证真实对话
```

会遇到的问题基本都在「六、常见问题」里，其中前三条是这次实机踩过的硬坑。

---

## 一、这是什么模型

Qwen3.8-27B 是 **dense 27B 的视觉语言模型**，不是图像分类模型。

| 项 | 值 |
|---|---|
| 架构 | 48 层 Gated DeltaNet（线性注意力）+ 16 层 Gated Attention，共 64 层 |
| 参数 | 27B（dense，非 MoE） |
| 上下文 | 262,144 原生，可扩至 1,000,000 |
| 多模态 | 有 Vision Encoder，可理解图像和视频；**纯文本对话不需要它** |
| Thinking | 默认开启，可按请求关闭 |
| MTP | 模型自带 Multi-Token Prediction 头，可做投机解码加速 |

**架构带来的显存优势**：只有 16 层全注意力需要 KV cache，每 token 仅 **64 KB**。
作为对比，64 层全注意力的同规模模型需要约 262 KB/token——**省了 4 倍**。
这就是为什么它在 24GB 卡上还能给到 64K 上下文。

---

## 二、前置条件

| 项 | 要求 |
|---|---|
| GPU | **显存 ≥ 20GB**（24GB 最佳）。16GB 需降到 IQ4_XS + 32K 上下文 |
| 驱动 | 支持 CUDA 12.8 及以上 |
| 磁盘 | 数据盘 ≥ 25GB（模型 15.43 GiB + MTP 1.28 GiB + 缓冲） |
| 内存 | ≥ 32GB（加载时有缓冲） |
| 网络 | 能访问 `hf-mirror.com`；GitHub 走镜像或开「学术资源加速」 |

**为什么必须是 24GB**：Q4_K_M 权重是 15.43 GiB，加上 MTP（1.28 GiB）、
64K 上下文的 KV cache（4 GiB）和运行时开销（约 1 GiB），合计约 21.7 GiB。

---

## 三、快速开始（5 步跑通）

所有脚本位于 `skills/qwen3.8-27b-llamacpp-deploy/scripts/`，**在实例上按顺序执行**。

```bash
# 0. 环境检查（确认卡、驱动、CUDA、磁盘、网络）
bash step0_env_check.sh

# 1. 安装 llama.cpp（预编译包，约 220MB，无需编译）
bash step1_install_llamacpp.sh cuda-12.8

# 2. 下载模型（15.43 GiB + MTP 1.28 GiB，支持断点续传）
bash step2_download_model.sh

# 3. 启动服务（前台运行，日志同时写入 llama-server.log）
bash step3_serve.sh --ctx 65536

# 4. 验证调用（另开一个终端）
bash step4_verify.sh
```

第 4 步输出 `✅ 部署成功：服务可调用` 即完成。

---

## 四、分步详解

### Step 0：环境检查

```bash
bash step0_env_check.sh
```

检查六项：GPU 型号与显存、CUDA 版本、磁盘空间、内存、工具链、下载源连通性。

**它会自动决定后续用哪个预编译包**：

| 检测到的 CUDA | 选用的包 |
|---|---|
| ≥ 13.0 | `cuda-13.5` |
| 12.8 – 12.x | `cuda-12.8` |
| < 12.8 | 警告，建议先试 12.8 包，失败则源码编译 |

**验收标准**：输出 `环境检查通过，可以进入 Step 1`。

---

### Step 1：安装 llama.cpp

```bash
bash step1_install_llamacpp.sh cuda-12.8
```

**为什么不用编译**：llama.cpp 官方 release 提供了预编译的 Linux CUDA 包
（`llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz`，约 220MB）。
只有 CUDA < 12.8 时才需要自己编译。

**脚本做了什么**：
1. 下载主程序包（多镜像回退：官方 → ghfast.top → gh-proxy.com）
2. 下载 CUDA runtime 包（约 567MB，系统已有 CUDA 时可跳过）
3. 解压到 `/root/autodl-tmp/llama.cpp`
4. 把二进制目录写入 `~/.bashrc`
5. **实际执行 `llama-cli --version` 验证**（不是只看文件存在）

**验收标准**：`llama-cli --version` 有版本输出。
如果报 `error while loading shared libraries`，说明 CUDA 版本不匹配，
用 `ldd $(which llama-cli) | grep "not found"` 定位。

---

### Step 2：下载模型

```bash
# 标准配置：Q4_K_M + MTP
bash step2_download_model.sh

# 只要纯文本、不要 MTP
bash step2_download_model.sh --no-mtp

# 需要图像识别能力（额外 0.86 GiB）
bash step2_download_model.sh --with-mmproj

# 换量化档（显存紧张时）
bash step2_download_model.sh --quant UD-IQ4_XS
```

**量化档选择**：

| 量化档 | 大小 | 24G 卡可给上下文 | 质量 | 适用 |
|---|---|---|---|---|
| **UD-Q4_K_M** | **15.43 GiB** | 64K | 高 | **推荐默认** |
| UD-IQ4_XS | 13.37 GiB | 128K（贴边） | 接近 Q4 | 想要更长上下文 |
| UD-Q5_K_M | 18.51 GiB | 32K | 更高 | 质量优先 |
| UD-Q3_K_XL | 12.24 GiB | 64K | 中 | 16GB 卡 |
| UD-IQ3_XXS | 10.18 GiB | 32K | 中低 | 12GB 卡 |
| UD-IQ2_XS | 7.10 GiB | 32K | 低 | 12GB 卡 + 长上下文 |

**这个脚本带字节级校验**：内置各量化档的精确字节数（来自 HF API），
下载完成后比对，不匹配就报错并提示重跑续传。

**注意磁盘路径**：模型必须放 `/root/autodl-tmp`（数据盘），
系统盘通常只有 30GB，放不下。

---

### Step 3：启动服务

```bash
bash step3_serve.sh --ctx 65536
```

**核心参数**：

| 参数 | 值 | 说明 |
|---|---|---|
| `-m` | 模型路径 | 主模型 gguf |
| `-c` | 65536 | 上下文长度。这是显存与能力的主要权衡点 |
| `-ngl` | 99 | 全部层放 GPU。显存不足时降低此值走 CPU offload |
| `--host` | 0.0.0.0 | 必须，否则容器外访问不到 |
| `--port` | **6006** | AutoDL 平台映射的公网端口 |
| `-fa` | on | Flash Attention，长上下文提速 |
| `--jinja` | — | 启用模型自带 chat template |
| `--metrics` | — | 暴露 /metrics 供监控 |

**MTP 投机解码**：脚本会先探测当前 llama.cpp 版本的参数名
（`--spec-draft-n-max` 或旧版 `--draft-max`），再决定是否启用，避免版本差异导致启动失败。

**显存预算（24GB 卡）**：

```
Q4_K_M 权重        15.43 GiB
MTP draft           1.28 GiB
KV cache 64K        4.00 GiB   (64 KB/token × 65536)
运行时开销          ~1.00 GiB
────────────────────────────
合计               21.71 GiB  →  余 2.3 GiB
```

**如果显存不够**（报 OOM 或被 kill），按这个顺序降级：
1. 上下文 65536 → 32768（省 2 GiB）
2. 去掉 MTP（省 1.28 GiB）
3. 换 IQ4_XS 量化档（省 2 GiB）

---

### Step 4：验证调用

```bash
# 测本地
bash step4_verify.sh

# 测公网地址（从 AutoDL 控制台「自定义服务」复制的地址）
bash step4_verify.sh https://u1234-xxxx.nmb2.seetacloud.com:8443
```

四项检查：
1. `/health` 返回 200
2. `/v1/models` 返回模型列表
3. **`/v1/chat/completions` 返回非空 content**（核心验收）
4. 性能采样：生成 tokens 数 / 耗时 / tokens per second

**关于 thinking**：请求里带了
`"chat_template_kwargs": {"enable_thinking": false}`。
这个模型 thinking 默认开启，不关的话返回体里会先有一大段 `reasoning_content`，
首 token 延迟和 token 消耗都会翻倍。普通对话建议关掉。

---

### Step 5：优化对照实验（可选，但这是加分项）

```bash
# 当前配置下测 3 次，结果追加到 CSV
bash step5_bench.sh --label "Q4KM+mtp2+64k"
```

**手工跑三组对照**：

```bash
# A. 基线（MTP 开，64K）
bash step3_serve.sh --ctx 65536 &          # 等就绪
bash step5_bench.sh --label "Q4KM_mtp2_64k"

# B. 关 MTP（验证 MTP 实际收益）
pkill llama-server
bash step3_serve.sh --ctx 65536 --no-mtp &
bash step5_bench.sh --label "Q4KM_nomtp_64k"

# C. 降 MTP 深度
pkill llama-server
bash step3_serve.sh --ctx 65536 --draft-n 1 &
bash step5_bench.sh --label "Q4KM_mtp1_64k"

# D. 上下文缩放（32K）
pkill llama-server
bash step3_serve.sh --ctx 32768 &
bash step5_bench.sh --label "Q4KM_mtp2_32k"
```

**结果在** `/root/autodl-tmp/bench_results.csv`，字段：

```
label,repeat,ttft_ms,total_ms,completion_tokens,tokens_per_s,vram_used_mib
```

**这三组数据能回答三个问题**：
1. MTP 在这张卡上到底加速了多少（文档说 1.4×–2.2×，但硬件相关）
2. 投机深度 2 是不是最优（unsloth 说"不要假设 2 最优"）
3. 上下文从 64K 降到 32K 换来多少速度（验证是否真的带宽瓶颈）

---

## 五、对外提供服务

### 获取公网地址

AutoDL 实例**没有独立公网 IP**，但平台把 **6006 和 6008 端口**映射到了公网：

1. 控制台 → 容器实例 → 找到你的实例
2. 点「自定义服务」
3. 复制形如 `https://u1234-abcdef.nmb2.seetacloud.com:8443` 的地址

**实测结论（2026-12，RTX 4090D 实例）**：在该实例的控制台里**没有找到 6006 端口映射入口**，
个人用户实际拿不到公网 URL。官方文档的表述是两条规则并存——「开放端口需要企业认证」
限制的是**开放任意端口**，而 6006/6008 的映射虽写着「默认提供」，入口却未必对该实例类型开放。

因此**推荐直接走 SSH 隧道**，本仓库提供了现成脚本：

```bash
# 方式一：用脚本（自动读取 .env 凭据，无需手输密码）
python skills/qwen3.8-27b-llamacpp-deploy/scripts/tunnel.py              # 前台运行，本地 16006 → 远端 6006
python skills/qwen3.8-27b-llamacpp-deploy/scripts/tunnel.py --once       # 起隧道后自检一次并退出

# 方式二：用系统 ssh
ssh -p <端口> -L 6006:127.0.0.1:6006 root@connect.<region>.seetacloud.com
```

隧道的实测输出：

```
SSH 已连接，建立隧道 127.0.0.1:16006 -> 127.0.0.1:6006
[自检] health -> HTTP 200
[自检] 调用成功
   content: 我是通义千问（Qwen），一个由阿里巴巴通义实验室独立开发的大语言模型。
   timings: {'prompt_per_second': 139.7, 'predicted_per_second': 104.4,
             'draft_n': 16, 'draft_n_accepted': 13}
```

注意 `draft_n_accepted: 13 / draft_n: 16` = **81.25% 的投机接受率**，这是 MTP 能提速 1.63× 的直接原因。

### 调用方式

标准 OpenAI SDK 即可：

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://你的地址/v1",   # 注意结尾是 /v1
    api_key="not-needed",             # llama.cpp 不校验
)

resp = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "你好"}],
    temperature=0.7,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
```

---

## 六、常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `llama-cli` 报 `GLIBCXX_3.4.32` / `GLIBC_2.38` not found | 官方预编译包在 Ubuntu 24.04(glibc 2.39) 上构建，本机 glibc 2.35 不够 | **改用源码编译**（见下方「源码编译」小节） |
| `llama-cli` 报其他 shared library not found | CUDA 版本不匹配 | `ldd $(which llama-cli) \| grep "not found"` 定位 |
| GitHub 上所有源码/二进制都下载超时或截断 | 云主机到 GitHub 链路差，各类代理均不可靠 | **本地走代理下载 → SFTP 上传**（见下方「离线搬运」小节） |
| 模型输出全是乱码（如 `///////`） | **GGUF 文件被拼接损坏** | 核对字节数是否为 16,564,259,744；不等则删除后单源完整重下 |
| 模型下载大小不符 | **跨源续传把两个源的文件拼在一起** | **不要用 `-C -` 跨源续传**。删除文件，单源从头完整下载，用字节数严格校验 |
| 脚本上传后在 Linux 上执行无输出、退出码 2 | 文件是 CRLF 换行 | 上传前 `tr -d '\r' < f > f.tmp && mv f.tmp f` |
| 本地执行 ssh/scp 时远端路径变成 `C:/Program Files/Git/...` | Git Bash 的 MSYS 路径自动转换 | 命令前加 `MSYS_NO_PATHCONV=1` |
| 脚本判断「二进制可执行」但实际跑不起来 | `cmd \| head` 取的是 `head` 的退出码，恒为 0 | 改为 `cmd > /tmp/out 2>&1; RC=$?`，用 RC 判断 |
| tar 包 `tar -tzf` 报损坏但能解压出部分文件 | 下载被截断，包尾不完整 | 用 `gzip -t` 校验；不足预期字节数就重下，不要用残缺包 |
| 启动即 OOM / 被 kill | 上下文或量化档太大 | 按 Step 3 的降级顺序处理 |
| 返回 content 为空但有 reasoning_content | thinking 未关闭 | 请求加 `chat_template_kwargs.enable_thinking=false` |
| 公网访问 404 / 连不上 | 6006 映射未生效 | 用 SSH 隧道；或确认地址端口正确 |
| `--spec-draft-n-max` 未知参数 | llama.cpp 版本较旧 | 脚本会自动探测，降级用 `--draft-max` 或不用 MTP |

### 源码编译（glibc 不足时）

```bash
# 1. 本机（有代理）下载源码，走代理是关键
curl -x http://127.0.0.1:33210 -fL -o llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13171.tar.gz
gzip -t llama.tar.gz || echo "包不完整，重下"

# 2. 断点续传的替代方案：SFTP 上传（AutoDL 的 SFTP 可用）
#    注意：路径用 Windows 格式，否则 Python 读不到 Git Bash 的 /tmp
python -c "import paramiko; c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy()); c.connect(host,port=port,username='root',password=pw); s=c.open_sftp(); s.put(r'D:\path\llama.tar.gz','/root/autodl-tmp/llama.tar.gz')"

# 3. 服务器端编译（128 核约 20 分钟）
tar -xzf llama.tar.gz -C /root/autodl-tmp/llama.cpp-full
cd /root/autodl-tmp/llama.cpp-full/llama.cpp-b13171
export PATH=/usr/local/cuda/bin:$PATH
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release -j 64
```

**关键坑**：如果源码包不完整，`tools/` 下会缺 `tts`、`results`，顶层会缺 `vendor`（nlohmann json 等），
`common` 强依赖 `vendor`，缺了必然编译失败。逐个注释 `add_subdirectory` 只能治标——
**必须拿到完整包**（用 `gzip -t` 校验 + 字节数比对）。

### 离线搬运

云主机访问 GitHub 全线不通时，最可靠的办法是**借本地代理下载再上传**：

```bash
# 本地（假设代理在 33210）
curl -x http://127.0.0.1:33210 -fL -o pkg.tar.gz <github_url>
gzip -t pkg.tar.gz                    # 必须校验
# 再经 SFTP 上传（40MB 约 24 秒）
```

实测：本地走代理 10.2 MB/s，4 秒下完 40.7MB；云主机直连 110 秒只下 1.6MB。

### 下载源选择（实测）

| 源 | 实测速度 | 说明 |
|---|---|---|
| **ModelScope** | **7.2 MB/s** | 默认选它 |
| hf-mirror | 0.12 MB/s | 慢 60 倍，仅在 ModelScope 不可用时回退 |

**严禁跨源续传**：两源的分块边界不同，`curl -C -` 会把两个文件拼成损坏品
（实测比预期多出 32,768 字节，模型能加载但输出全是乱码）。

---

## 七、实测性能与成本

### 性能基线（RTX 4090D 24G，Q4_K_M，64K 上下文）

| 配置 | 生成速度 | 显存 | 加速比 |
|---|---|---|---|
| 无 MTP | 52.7 t/s | 20090 MiB | 1.00× |
| MTP depth=1 | 75.7 t/s | 21644 MiB | 1.44× |
| **MTP depth=2** | **83.7–86.1 t/s** | 21658 MiB | **1.63×** |
| MTP depth=3 | 88.0 t/s | 21672 MiB | 1.67× |
| MTP + `--parallel 1` | 83.7 t/s | 21178 MiB | — |

MTP 投机接受率：**81.25%**（13/16）。

### 长上下文代价（无 MTP，单槽 `--parallel 1`）

每层测量前重启服务以清空前缀缓存，确保 `prompt_n` 反映真实长度：

| prompt 长度 | 预填充速度 | decode 速度 | 相对空上下文 |
|---|---|---|---|
| ~200 tokens | 180 t/s | 52.6 t/s | — |
| **15,998 tokens** | 2981 t/s | **49.0 t/s** | -6.8% |
| **32,000 tokens** | 2791 t/s | **45.4 t/s** | -13.7% |
| **48,002 tokens** | 2611 t/s | **43.2 t/s** | -17.9% |

原始数据：`artifacts/bench_results.csv` 中的 `long_ctx_32000/64000/96000` 三行。

上下文上限：**64K 可用；128K 报 `cudaMalloc failed: out of memory`**。

### 成本估算

RTX 3090 24G @ ¥1.32/时（AutoDL 会员价）：

| 阶段 | 模式 | 耗时 | 花费 |
|---|---|---|---|
| 环境检查 + 装 llama.cpp | 无卡 ¥0.1/时 | ~15 分钟 | ¥0.03 |
| 下载模型 15.43 GiB | 无卡 | ~20 分钟 | ¥0.03 |
| 启动 + 验证 | 3090 ¥1.32/时 | ~30 分钟 | ¥0.66 |
| 三组对照实验 | 3090 | ~60 分钟 | ¥1.32 |
| **合计** | | | **约 ¥2.0** |

---

## 八、文件说明

```
qwen3.8-27b-llamacpp-deploy/              # 仓库根
├── README.md                             # 本文档：完整部署步骤 + 全部实测数据
├── LICENSE                               # MIT
├── .gitignore                            # 排除凭据、模型权重、缓存
├── .claude-plugin/
│   └── marketplace.json                  # 插件清单，支持 /plugin install
├── skills/
│   └── qwen3.8-27b-llamacpp-deploy/
│       ├── SKILL.md                      # 技能定义（agent 读，只含决策结论）
│       └── scripts/                      # 14 个部署与测试脚本
│           ├── step0_env_check.sh        # 环境检查（GPU/CUDA/glibc/磁盘/网络）
│           ├── step1_install_llamacpp.sh # 预编译包路径（glibc ≥ 2.38）
│           ├── step1b_build_from_source.sh # 源码编译（⚠ 自动下载实测失败，需离线搬运）
│           ├── build_manual.sh           # 手动编译（指定源码目录）
│           ├── step2_download_model.sh   # 下载模型 + 字节级校验（默认 ModelScope）
│           ├── redownload_clean.sh       # 干净重下（不续传，修复损坏文件）
│           ├── start_server.sh           # 启动 llama-server（单槽 64K）
│           ├── start_server_mtp.sh       # 启动 + MTP 投机解码
│           ├── step4_verify.sh           # 验证 OpenAI 兼容 API
│           ├── bench.sh                  # 短 prompt 基准（取 llama.cpp timings）
│           ├── bench_long.sh             # 真实长 prompt 基准
│           ├── tunnel.py                 # SSH 隧道（本地 16006 → 远端 6006）
│           ├── remote.py                 # SSH 远程执行/上传工具
│           └── connect_test.py           # 连接测试（多密码形态自动尝试）
└── artifacts/                            # 实机原始数据存档
    ├── bench_results.csv                 # 21 条基准记录
    ├── build_success.log                 # 编译成功日志
    └── server_mtp.log                    # 服务启动与推理日志
```

### 安装为 Claude Code 插件

```bash
/plugin marketplace add https://github.com/fucha1122/qwen3.8-27b-llamacpp-deploy
/plugin install qwen38-llamacpp-deploy@qwen3.8-27b-llamacpp-deploy
```

或者直接拷 `skills/qwen3.8-27b-llamacpp-deploy/` 到你的 `~/.claude/skills/` 下。

**工具脚本说明**：

- `remote.py`：通过 paramiko 执行远端命令和上传文件。上传走 base64 分块（绕开 SFTP 路径问题），
  执行支持实时流式输出。Windows 上调用需加 `MSYS_NO_PATHCONV=1` 防止 Git Bash 改写路径。
- `tunnel.py`：建立 SSH 端口转发，让本地机器能调用远端服务。`--once` 参数会自检一次后退出，
  已验证可返回真实模型回复。
- `connect_test.py`：首次连接时用，会依次尝试密码的多种形态（原样／去逗号／分段），
  成功后输出 GPU 和系统信息。

### artifacts/ —— 实机原始存档

从部署实例下载回来的第一手数据，可离线核对本 README 中的所有性能数字：

| 文件 | 内容 |
|---|---|
| `bench_results.csv` | 全部基准测试原始记录（15 条，含 label/run/prompt_tps/gen_tps/vram） |
| `build_success.log` | 源码编译成功那一轮的完整日志 |
| `server_mtp.log` | MTP 服务的启动与推理日志（含 `n_slots`、加载耗时） |
| `download_clean.log` | 干净重下模型的完整 curl 日志（含字节进度） |

**这些是服务器关机后无法再取回的数据**，复现需要重新下载模型（约 36 分钟）+ 编译（约 20 分钟）。

---

## 九、已知限制

1. **未覆盖 128K 上下文**：24GB 卡上 128K 需要 IQ4_XS 且余量极薄，实测易 OOM。
2. **未覆盖多卡**：单卡方案，`-ngl` 只控制层数不控制卡数。
3. **未验证视觉输入**：mmproj 可下载，但 llama-server 的图像输入链路需额外验证。
4. **vLLM 路线未做**：该模型无官方 AWQ/GPTQ，社区量化下载量低（数千对比 unsloth GGUF 的 923 万），可靠性不足，故不作为主路线。
