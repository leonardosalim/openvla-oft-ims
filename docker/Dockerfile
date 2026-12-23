# Reproduction environment for OpenVLA-OFT on LIBERO (Kim, Finn, Liang, RSS 2025).
# Matches the authors' setup: Ubuntu 22.04, Python 3.10, PyTorch 2.2.0, CUDA 12.1,
# their transformers fork, LIBERO + robosuite 1.4.1. Headless MuJoCo rendering via EGL.
FROM nvidia/cuda:12.1.1-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    # Let the container use the GPU for both compute and OpenGL/EGL rendering
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    # Headless rendering of the simulator cameras on the GPU
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip git ca-certificates \
        libegl1 libgl1 libgles2 libglvnd0 libglib2.0-0 libsm6 libxext6 ffmpeg \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# Tell libglvnd to use the NVIDIA EGL driver injected by the NVIDIA container toolkit
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

RUN python -m pip install --upgrade "pip<25" setuptools wheel

# PyTorch version pinned by the authors (pyproject.toml)
RUN pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
        --index-url https://download.pytorch.org/whl/cu121

# Pinned upstream commits (recorded 2026-10-03)
ARG OFT_COMMIT=e4287e94541f459edc4feabc4e181f537cd569a8
ARG LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01

WORKDIR /opt
RUN git clone https://github.com/moojink/openvla-oft.git && \
    git -C openvla-oft checkout ${OFT_COMMIT} && \
    git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git && \
    git -C LIBERO checkout ${LIBERO_COMMIT}

# OpenVLA-OFT (pulls the authors' transformers fork for parallel decoding).
# flash-attn is skipped: it is only used for training (commented out in openvla_utils.py).
RUN pip install -e /opt/openvla-oft

# robosuite pulls in evdev (keyboard teleop), which builds from source and needs a C compiler
RUN apt-get update && apt-get install -y --no-install-recommends build-essential linux-libc-dev \
    && rm -rf /var/lib/apt/lists/*

# LIBERO + simulator, following openvla-oft/LIBERO.md
RUN pip install -e /opt/LIBERO && \
    pip install -r /opt/openvla-oft/experiments/robot/libero/libero_requirements.txt && \
    pip install "mujoco==3.1.6" "numpy<2"

# Version drift fix: the newest tensorflow-metadata needs protobuf>=5, but TensorFlow 2.15 pins protobuf 4.x.
# 1.14.0 is the release contemporary with the authors' tensorflow_datasets==4.9.3.
RUN pip install --no-deps "tensorflow-metadata==1.14.0"

# Pre-create LIBERO's config so its first import does not stop at an interactive prompt
RUN mkdir -p /root/.libero && printf '%s\n' \
    "benchmark_root: /opt/LIBERO/libero/libero" \
    "bddl_files: /opt/LIBERO/libero/libero/bddl_files" \
    "init_states: /opt/LIBERO/libero/libero/init_files" \
    "datasets: /opt/LIBERO/libero/datasets" \
    "assets: /opt/LIBERO/libero/libero/assets" \
    > /root/.libero/config.yaml

# LIBERO's top-level folder has no __init__.py, so the modern editable install is not importable;
# put it on the path directly
ENV PYTHONPATH=/opt/LIBERO

# Our scripts are mounted at /workspace at run time (see README), so edits need no rebuild
WORKDIR /opt/openvla-oft
