FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY llmgateway ./llmgateway
RUN pip install --no-cache-dir .
COPY gateway.example.yaml /config/gateway.yaml
ENV GATEWAY_CONFIG=/config/gateway.yaml
EXPOSE 8040
CMD ["uvicorn", "llmgateway.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8040"]
