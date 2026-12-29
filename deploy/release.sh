#!/bin/sh
# Day 29 一键发布：回滚点 → 构建 → eval 门禁 → 切换 → 健康检查 → 冒烟（失败自动回滚）。
#
#   ./deploy/release.sh                # 版本号默认 年月日-时分
#   ./deploy/release.sh v1.2.0         # 指定版本
#   SKIP_GATE=1 ./deploy/release.sh    # 紧急跳过 eval 门禁（不建议）
#
# 门禁不过（回退 >2%）退出码 2，运行中的服务不受影响。
set -eu
cd "$(dirname "$0")/.."

VERSION="${1:-$(date +%Y%m%d-%H%M)}"
HEALTH_URL="${HEALTH_URL:-http://localhost:8010/healthz}"
say() { printf '\n== %s ==\n' "$1"; }

wait_health() {
  i=0
  while [ "$i" -lt 45 ]; do
    if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    i=$((i + 1))
    sleep 2
  done
  return 1
}

rollback() {
  echo "!! 发布失败，回滚上一版"
  for svc in api worker; do
    if docker image inspect "rag-agent-$svc:previous" >/dev/null 2>&1; then
      docker tag "rag-agent-$svc:previous" "rag-agent-$svc:latest"
    fi
  done
  docker compose up -d --no-build || true
  if wait_health; then
    echo "已回滚，健康检查通过"
  else
    echo "回滚后健康检查仍失败，请人工介入：docker compose logs api"
  fi
  exit 1
}

say "1/6 记录回滚点（当前 latest → :previous）"
for svc in api worker; do
  if docker image inspect "rag-agent-$svc:latest" >/dev/null 2>&1; then
    docker tag "rag-agent-$svc:latest" "rag-agent-$svc:previous"
    echo "  rag-agent-$svc:previous 已更新"
  else
    echo "  rag-agent-$svc:latest 不存在（首次部署，无回滚点）"
  fi
done

say "2/6 构建镜像（${VERSION}）"
docker compose build

if [ "${SKIP_GATE:-0}" = "1" ]; then
  say "3/6 已跳过 eval 门禁（SKIP_GATE=1）"
else
  say "3/6 eval 门禁（新镜像 / 离线 46 条 / 回退 >2% 阻止发布）"
  if ! docker compose run --rm --no-deps --entrypoint python \
      -e META_DB=/tmp/ci-gate-meta.db -e DATA_DIR=/tmp/ci-gate-data \
      -e STORE=memory -e EMBED_PROVIDER=hash \
      api scripts/eval_week4.py \
      --compare data/eval/week4_baseline.json --gate \
      --out /tmp/week4_release.json; then
    echo "eval 门禁未通过，取消发布（运行中的服务未受影响）"
    exit 2
  fi
fi

say "4/6 打版本标签并切换"
docker tag rag-agent-api:latest "rag-agent-api:$VERSION"
docker tag rag-agent-worker:latest "rag-agent-worker:$VERSION"
docker compose up -d

say "5/6 健康检查（最长 90s）"
wait_health || rollback
curl -fsS "$HEALTH_URL" | head -c 300
echo

say "6/6 冒烟（健康检查 + 队列回环，worker 需在线）"
docker compose exec -T -e PYTHONPATH=/app api \
  python scripts/ci.py --stages smoke || rollback

printf '\n发布完成：%s\n回滚命令：docker tag rag-agent-api:previous rag-agent-api:latest && docker compose up -d --no-build\n' "$VERSION"
