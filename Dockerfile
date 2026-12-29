# 全部依赖走 uv（含 ffmpeg 的 Python 发行版），不碰 apt / Debian 源
FROM python:3.12-slim AS builder
ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir uv
WORKDIR /build
COPY requirements.txt .
RUN uv venv /opt/venv \
    && VIRTUAL_ENV=/opt/venv uv pip install --index-url "$PIP_INDEX_URL" -r requirements.txt

# 发布包使用 PyPI 安装对应架构依赖。
COPY requirements-graph.txt .
RUN VIRTUAL_ENV=/opt/venv uv pip install -r requirements-graph.txt

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai \
    PATH="/opt/venv/bin:$PATH"
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY app ./app
COPY scripts ./scripts
COPY configs ./configs
COPY tests ./tests
COPY deploy/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh \
    && ln -sf "$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" /usr/local/bin/ffmpeg \
    && useradd -m -u 10001 appuser \
    && mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser
EXPOSE 8010
# Liveness only：/healthz 永远 200（degraded 也是），Milvus 故障时重启容器无效；
# 就绪状态用 /readyz（degraded → 503）给 LB/监控消费。
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8010/healthz',timeout=3).status==200 else 1)"
ENTRYPOINT ["/app/entrypoint.sh"]
