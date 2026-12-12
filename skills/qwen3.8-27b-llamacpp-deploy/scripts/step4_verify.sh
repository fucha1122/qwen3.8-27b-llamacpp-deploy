#!/bin/bash
# Step 4: 验证 OpenAI 兼容 API（这是「成功调用会话」的验收脚本）
# 用法：
#   bash step4_verify.sh                      # 测本地 127.0.0.1:6006
#   bash step4_verify.sh https://xxx.autodl.com   # 测公网地址
set -u

BASE="${1:-http://127.0.0.1:6006}"
PASS=0
FAIL=0

ok()  { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }

echo "=========================================="
echo " Step 4: 验证服务"
echo " 地址: ${BASE}"
echo "=========================================="

# ---------- 1. 健康检查 ----------
echo
echo "[1/4] 健康检查 /health"
CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 "${BASE}/health")
[ "${CODE}" = "200" ] && ok "health -> 200" || bad "health -> ${CODE}（服务可能未就绪）"

# ---------- 2. 模型列表 ----------
echo
echo "[2/4] 模型列表 /v1/models"
MODELS=$(curl -s --max-time 10 "${BASE}/v1/models")
if echo "${MODELS}" | grep -q '"id"'; then
    ok "返回模型列表"
    echo "${MODELS}" | python3 -c "
import json,sys
try:
    d=json.load(sys.stdin)
    for m in d.get('data',[]):
        print('        model id:', m.get('id'))
except Exception as e:
    print('        解析失败:', e)
" 2>/dev/null || echo "        ${MODELS:0:200}"
else
    bad "模型列表异常: ${MODELS:0:200}"
fi

# ---------- 3. 真实对话调用（核心验收） ----------
echo
echo "[3/4] 对话调用 /v1/chat/completions"
PROMPT="用一句中文回答：1+1等于几？"
RESP=$(curl -s --max-time 300 "${BASE}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"qwen3.8-27b\",
      \"messages\": [{\"role\": \"user\", \"content\": \"${PROMPT}\"}],
      \"temperature\": 0.7,
      \"max_tokens\": 128,
      \"chat_template_kwargs\": {\"enable_thinking\": false}
    }")

CONTENT=$(echo "${RESP}" | python3 -c "
import json,sys
try:
    d=json.load(sys.stdin)
    if 'error' in d:
        print('ERROR:'+str(d['error'])[:300]); sys.exit()
    msg=d['choices'][0]['message']
    c=msg.get('content') or ''
    r=msg.get('reasoning_content') or ''
    print(('CONTENT:'+c).replace(chr(10),' '))
    if r: print(('REASONING:'+r[:200]).replace(chr(10),' '))
    print('USAGE:prompt=%s completion=%s' % (d.get('usage',{}).get('prompt_tokens'), d.get('usage',{}).get('completion_tokens')))
except Exception as e:
    print('PARSE_FAIL:'+str(e)+' | raw=' + sys.stdin.read()[:200])
" 2>/dev/null)

if echo "${CONTENT}" | grep -q "^CONTENT:"; then
    BODY=$(echo "${CONTENT}" | grep "^CONTENT:" | sed 's/^CONTENT://')
    if [ -n "${BODY}" ] && [ "${BODY}" != " " ]; then
        ok "会话返回非空: ${BODY:0:120}"
    else
        bad "会话返回为空（thinking 可能未关闭，检查 chat_template_kwargs）"
    fi
    echo "${CONTENT}" | grep "^USAGE:" | sed 's/^/        /'
else
    bad "调用失败: ${CONTENT:0:300}"
fi

# ---------- 4. 延迟与吞吐 ----------
echo
echo "[4/4] 性能采样（单次请求）"
START=$(date +%s%N)
curl -s --max-time 300 "${BASE}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"数一下 1 到 20"}],"max_tokens":256,"temperature":0.7,"chat_template_kwargs":{"enable_thinking":false}}' \
    -o /tmp/perf_resp.json
END=$(date +%s%N)
ELAPSED_MS=$(( (END - START) / 1000000 ))
TOKENS=$(python3 -c "
import json
try:
    d=json.load(open('/tmp/perf_resp.json'))
    print(d.get('usage',{}).get('completion_tokens',0))
except: print(0)
" 2>/dev/null)
if [ "${TOKENS}" -gt 0 ] && [ "${ELAPSED_MS}" -gt 0 ]; then
    TPS=$(python3 -c "print(f'{${TOKENS}/(${ELAPSED_MS}/1000):.2f}')")
    ok "生成 ${TOKENS} tokens / ${ELAPSED_MS} ms  =>  ${TPS} tokens/s"
else
    bad "性能采样失败"
fi

# ---------- 汇总 ----------
echo
echo "=========================================="
echo " 结果: ${PASS} 通过, ${FAIL} 失败"
echo "=========================================="
[ "${FAIL}" -eq 0 ] && echo "✅ 部署成功：服务可调用" || echo "❌ 存在失败项，见上方输出"
exit $([ "${FAIL}" -eq 0 ] && echo 0 || echo 1)
