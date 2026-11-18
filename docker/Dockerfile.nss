# NSS Benchmark Factory worker image (docs/benchmark_factory/NSS_vast_deployment.md §3).
# Build (author, once):  docker buildx build --platform linux/amd64 -f docker/Dockerfile.nss \
#                          --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t <registry>/moqnas-nss:1 --push .
# then pin the image in vast_deployment.yaml as <registry>/moqnas-nss@sha256:<digest>. Code is NOT baked in: each run
# receives a `git archive` of the exact commit (sync.sh), so the image only fixes the software stack.
ARG BASE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
FROM ${BASE}
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-pip rsync git \
        ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/nss && /opt/nss/bin/pip install --upgrade pip
COPY docker/requirements-nss-cuda.txt /opt/requirements.txt
RUN /opt/nss/bin/pip install --extra-index-url ${TORCH_INDEX} -r /opt/requirements.txt
ENV PATH=/opt/nss/bin:$PATH
WORKDIR /workspace
