# Cloud image for bcwm: CUDA 12 + cuDNN runtime, Python 3.11, JAX with CUDA wheels, MuJoCo EGL rendering.
#
#   docker build -f docker/Dockerfile -t bcwm:cloud .          (from the repo root; build on the GPU box)
#   docker run --gpus all --rm -it bcwm:cloud pytest -v
#
# See docs/cloud.md for the full runbook.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Ubuntu 22.04 ships Python 3.10; the package needs >= 3.11, so take 3.11 from the deadsnakes PPA.
# libegl1 / libgl1 / libosmesa6: MuJoCo rendering (EGL on the GPU, OSMesa as the software fallback).
# zip / unzip: scripts/fetch_vd4rl.sh recombines split zip archives.
RUN apt-get update \
 && apt-get install -y --no-install-recommends software-properties-common ca-certificates \
 && add-apt-repository -y ppa:deadsnakes/ppa \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
        libegl1 libgl1 libosmesa6 \
        zip unzip \
 && apt-get purge -y software-properties-common \
 && apt-get autoremove -y \
 && apt-get clean \
 && find /var/lib/apt/lists -type f -delete

RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# NVIDIA's EGL driver is only mounted into the container with the `graphics` capability.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    MUJOCO_GL=egl

WORKDIR /app

# Dependency layers come before the source copy, so editing the code does not reinstall jax or the rest.
# Every install is constrained by constraints.txt: the exact versions the test suite passed with locally.
COPY constraints.txt /app/constraints.txt
# JAX first, so the CUDA build is the one that satisfies the package's `jax>=...` requirement.
RUN pip install --no-cache-dir -c /app/constraints.txt "jax[cuda12]==0.10.2"
# Install the dependencies named in pyproject.toml (runtime + dev extra) from the file alone.
COPY pyproject.toml /app/pyproject.toml
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print('\\n'.join(p['dependencies'] + p['optional-dependencies']['dev']))" > /tmp/requirements.txt \
 && pip install --no-cache-dir -c /app/constraints.txt -r /tmp/requirements.txt gdown

# Only now the source; everything is already installed, so this just links the package in editable mode.
COPY . /app
RUN pip install --no-cache-dir -c /app/constraints.txt -e '.[dev]'

CMD ["bash"]
