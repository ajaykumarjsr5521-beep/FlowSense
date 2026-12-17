FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY flowsense ./flowsense
RUN pip install --no-cache-dir -e ".[dev]"
COPY . .
# Yosys runs as WebAssembly (yowasp-yosys), so no system EDA install is needed
ENTRYPOINT ["flowsense"]
CMD ["--help"]
