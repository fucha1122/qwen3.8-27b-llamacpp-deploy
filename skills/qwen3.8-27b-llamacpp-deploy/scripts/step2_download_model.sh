#!/bin/bash
# Step 2: 下载 Qwen3.8-27B GGUF 模型
# 依据：unsloth 官方量化，main 为 UD-Q4_K_M 15.43 GiB；MTP 1.28 GiB；mmproj 0.86 GiB
# 用法：bash step2_download_model.sh [--no-mtp] [--with-mmproj] [--quant UD-Q4_K_M]
set -u

REPO="unsloth/Qwen3.8-27B-GGUF"
# 实测速度对比（AutoDL 内网，2026-12）：
#   ModelScope  7.17 MB/s  -> 15.4 GiB 约 36 分钟
#   hf-mirror   0.12 MB/s  -> 15.4 GiB 约 8.7 小时
# 因此默认走 ModelScope；--source hf 可切回 hf-mirror
SOURCE="${SOURCE:-modelscope}"
if [ "${SOURCE}" = "hf" ]; then
    BASE="https://hf-mirror.com/${REPO}/resolve/main"
else
    BASE="https://modelscope.cn/models/${REPO}/resolve/master"
fi
MODEL_DIR="/root/autodl-tmp/models/Qwen3.8-27B"

QUANT="UD-Q4_K_M"
WITH_MTP=1
WITH_MMPROJ=0

while [ $# -gt 0 ]; do
    case "$1" in
        --no-mtp)      WITH_MTP=0 ;;
        --with-mmproj) WITH_MMPROJ=1 ;;
        --quant)       QUANT="$2"; shift ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
    shift
done

# 各量化档的精确字节数（来自 HF API，用于校验下载完整性）
declare -A EXPECT_BYTES=(
    ["UD-Q4_K_M"]=16564259744
    ["UD-IQ4_XS"]=14352911264
    ["UD-Q5_K_M"]=19870878624
    ["UD-Q3_K_XL"]=13146393504
    ["UD-IQ3_XXS"]=10934860704
    ["UD-Q2_K_XL"]=9948666784
    ["UD-IQ2_XS"]=7625883648
)

MAIN_FILE="Qwen3.8-27B-${QUANT}.gguf"

echo "=========================================="
echo " Step 2: 下载模型"
echo " 量化档: ${QUANT}"
echo " 目标目录: ${MODEL_DIR}"
echo "=========================================="

mkdir -p "${MODEL_DIR}"

# ---------- 下载函数：断点续传 + 大小校验 ----------
fetch() {
    local url="$1" out="$2" expect="$3" label="$4"
    echo
    echo "[${label}] $(basename "${out}")"
    if [ -f "${out}" ]; then
        local cur
        cur=$(stat -c%s "${out}" 2>/dev/null || echo 0)
        if [ -n "${expect}" ] && [ "${cur}" = "${expect}" ]; then
            echo "  [OK] 已完整存在 ($(numfmt --to=iec "${cur}"))，跳过"
            return 0
        fi
        echo "  已存在 ${cur} 字节，继续断点续传"
    fi
    # -C - 断点续传；--retry 应对网络抖动
    if ! curl -fL -C - --retry 3 --retry-delay 5 --connect-timeout 20 \
            -o "${out}" "${url}"; then
        echo "  [FAIL] 下载失败: ${url}"
        return 1
    fi
    local got
    got=$(stat -c%s "${out}" 2>/dev/null || echo 0)
    if [ -n "${expect}" ] && [ "${got}" != "${expect}" ]; then
        echo "  [FAIL] 大小不符: 期望 ${expect}, 实际 ${got}（可能下载不完整，重跑本脚本会续传）"
        return 1
    fi
    echo "  [OK] $(numfmt --to=iec "${got}")"
    return 0
}

# ---------- 1. 主模型 ----------
EXPECT="${EXPECT_BYTES[${QUANT}]:-}"
if [ -z "${EXPECT}" ]; then
    echo "  [WARN] 未知量化档 ${QUANT}，跳过大小校验（仅能确认文件非空）"
fi
fetch "${BASE}/${MAIN_FILE}" "${MODEL_DIR}/${MAIN_FILE}" "${EXPECT}" "1/3 主模型" || exit 1

# ---------- 2. MTP（投机解码，可选） ----------
if [ "${WITH_MTP}" = "1" ]; then
    fetch "${BASE}/MTP/mtp-Qwen3.8-27B-Q4_0.gguf" \
          "${MODEL_DIR}/mtp-Qwen3.8-27B-Q4_0.gguf" \
          "1369590656" "2/3 MTP draft" || echo "  [WARN] MTP 下载失败，后续可不用 MTP 启动"
else
    echo
    echo "[2/3] MTP 已跳过（--no-mtp）"
fi

# ---------- 3. mmproj（视觉能力，可选） ----------
if [ "${WITH_MMPROJ}" = "1" ]; then
    fetch "${BASE}/mmproj-F16.gguf" \
          "${MODEL_DIR}/mmproj-F16.gguf" \
          "927607488" "3/3 视觉投影" || echo "  [WARN] mmproj 下载失败，将不支持图像输入"
else
    echo
    echo "[3/3] mmproj 已跳过（需要图像识别时加 --with-mmproj）"
fi

# ---------- 汇总 ----------
echo
echo "=========================================="
echo " Step 2 完成"
echo "=========================================="
ls -lh "${MODEL_DIR}"
echo
TOTAL=$(du -sh "${MODEL_DIR}" | cut -f1)
echo "总占用: ${TOTAL}"
