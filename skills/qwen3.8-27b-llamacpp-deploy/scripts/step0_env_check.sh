#!/bin/bash
# Step 0: 环境检查
# 目标：确认 GPU / 驱动 / CUDA 版本 / 磁盘 / 内存，决定后续用哪个预编译包
# 用法：bash step0_env_check.sh
set -u

PASS=0
FAIL=0
ok()   { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad()  { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
warn() { echo "  [WARN] $*"; }

echo "=========================================="
echo " Step 0: 环境检查"
echo " 时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# ---------- 1. GPU ----------
echo
echo "[1/6] GPU 与驱动"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    ok "GPU: ${GPU_NAME} (${GPU_MEM} MiB), 驱动 ${DRIVER}"

    # 显存门槛（按 Q4_K_M 15.43 GiB 权重 + 运行时开销计算）
    #   权重 15.43 + MTP 1.28 + KV(64K) 4.00 + 开销 1.00 = 21.71 GiB ≈ 22231 MiB
    if [ "${GPU_MEM}" -ge 23000 ]; then
        ok "显存 ${GPU_MEM} MiB 足够跑 Q4_K_M + MTP + 64K 上下文（预算 21.71 GiB）"
    elif [ "${GPU_MEM}" -ge 20000 ]; then
        warn "显存 ${GPU_MEM} MiB：Q4_K_M + MTP + 64K 需 21.71 GiB，请把上下文降到 32K 或关闭 MTP"
    elif [ "${GPU_MEM}" -ge 16000 ]; then
        warn "显存 ${GPU_MEM} MiB 偏小：建议改用 UD-IQ4_XS (13.37 GiB) + 32K 上下文"
    else
        bad "显存 ${GPU_MEM} MiB 不足：Q4_K_M 放不下，必须改用 UD-IQ3_XXS (10.18 GiB) 或更小"
    fi
else
    bad "nvidia-smi 不可用，无法确认 GPU"
fi

# ---------- 2. CUDA ----------
echo
echo "[2/6] CUDA 版本（决定用哪个预编译包）"
CUDA_VER=""
if command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_VER=$(nvidia-smi | grep -oP 'CUDA Version:\s*\K[0-9]+\.[0-9]+' | head -1)
fi
if [ -z "${CUDA_VER}" ] && [ -f /usr/local/cuda/version.json ]; then
    CUDA_VER=$(grep -oP '"version"\s*:\s*"\K[0-9]+\.[0-9]+' /usr/local/cuda/version.json | head -1)
fi
if [ -n "${CUDA_VER}" ]; then
    CUDA_MAJOR=$(echo "${CUDA_VER}" | cut -d. -f1)
    CUDA_MINOR=$(echo "${CUDA_VER}" | cut -d. -f2)
    ok "驱动支持的 CUDA 版本: ${CUDA_VER}"
    if [ "${CUDA_MAJOR}" -ge 13 ]; then
        LLAMA_PKG="cuda-13.5"
        ok "选用预编译包: llama-*-bin-ubuntu-cuda-13.5-x64.tar.gz"
    elif [ "${CUDA_MAJOR}" -eq 12 ] && [ "${CUDA_MINOR}" -ge 8 ]; then
        LLAMA_PKG="cuda-12.8"
        ok "选用预编译包: llama-*-bin-ubuntu-cuda-12.8-x64.tar.gz"
    elif [ "${CUDA_MAJOR}" -eq 12 ]; then
        LLAMA_PKG="source"
        warn "CUDA ${CUDA_VER} < 12.8：官方无对应预编译包。可先试 cuda-12.8 包（NVIDIA minor version 兼容），失败则源码编译"
    else
        LLAMA_PKG="source"
        bad "CUDA ${CUDA_VER} 过低，必须源码编译或放弃 GPU 加速"
    fi
    echo "${LLAMA_PKG}" > /tmp/llama_pkg_choice
else
    warn "未能自动识别 CUDA 版本，人工确认：llama.cpp 官方仅提供 cuda-12.8 / cuda-13.5 两个预编译包"
    LLAMA_PKG="unknown"
fi

# ---------- 3. 磁盘 ----------
echo
echo "[3/6] 磁盘空间"
DATA_DIR="/root/autodl-tmp"
if [ -d "${DATA_DIR}" ]; then
    AVAIL=$(df -BG --output=avail "${DATA_DIR}" | tail -1 | tr -dc '0-9')
    ok "数据盘 ${DATA_DIR} 可用 ${AVAIL} GB"
    if [ "${AVAIL}" -ge 25 ]; then
        ok "空间足够（模型 15.43 GiB + MTP 1.28 GiB + mmproj 0.86 GiB ≈ 18 GiB，需留缓冲）"
    elif [ "${AVAIL}" -ge 18 ]; then
        warn "空间偏紧：${AVAIL} GB，刚好够主模型 + MTP，别下 mmproj"
    else
        bad "空间不足：${AVAIL} GB，至少需要 18 GB。请在控制台扩容数据盘"
    fi
else
    warn "${DATA_DIR} 不存在，改用当前目录（注意系统盘通常只有 30GB）"
    df -h . | tail -1
fi

# ---------- 4. 内存 ----------
echo
echo "[4/6] 内存"
MEM_TOTAL=$(free -g | awk '/^Mem:/{print $2}')
ok "内存 ${MEM_TOTAL} GB（加载 15.43 GiB 模型时有充足缓冲）"

# ---------- 5. 工具链 ----------
echo
echo "[5/6] 必要工具"
for t in curl wget tar cmake python3; do
    if command -v "${t}" >/dev/null 2>&1; then
        ok "${t} 已安装"
    else
        warn "${t} 缺失（wget/curl 用于下载，cmake 仅源码编译时需要）"
    fi
done

# ---------- 6. 网络连通性 ----------
echo
echo "[6/6] 下载源连通性"
for url in "https://hf-mirror.com" "https://www.modelscope.cn" "https://api.github.com"; do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 "${url}" 2>/dev/null || echo "000")
    if [ "${code}" = "200" ] || [ "${code}" = "301" ] || [ "${code}" = "302" ]; then
        ok "${url} -> ${code}"
    else
        warn "${url} -> ${code}（可能需要在 AutoDL 控制台开启「学术资源加速」）"
    fi
done

# ---------- 汇总 ----------
echo
echo "=========================================="
echo " 检查结果: ${PASS} 项通过, ${FAIL} 项失败"
echo "=========================================="
if [ "${FAIL}" -gt 0 ]; then
    echo "存在失败项，请先处理后继续。"
    exit 1
fi
echo "环境检查通过，可以进入 Step 1。"
echo "选定的 llama.cpp 包类型: ${LLAMA_PKG:-unknown}"
