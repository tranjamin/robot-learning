# syntax=docker/dockerfile:1
# Tournament 1 image. CPU by default (the referee races on the CPU build); GPU=1 adds CUDA PyTorch and
# MuJoCo Warp for the GPU training environments (gpu_walk.py, gpu_race.py), NVIDIA GPU only.
#   docker build -t tournament1:cpu .
#   docker build -t tournament1:gpu --build-arg GPU=1 .
FROM python:3.10.22-slim

ARG TORCH_VERSION=2.14.1
ARG GPU=0

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    ffmpeg \
    make \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/1_Tournament

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
 && if [ "$GPU" = "1" ]; then pip install --no-cache-dir torch==${TORCH_VERSION} --extra-index-url https://download.pytorch.org/whl/cu126; \
    else pip install --no-cache-dir torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/cpu; fi \
 && pip install --no-cache-dir -r /tmp/requirements.txt \
 && if [ "$GPU" = "1" ]; then pip install --no-cache-dir mujoco-warp==3.17.0; fi \
 && rm -f /tmp/requirements.txt

ENV MUJOCO_GL=egl \
    MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Install check (~15 s): the build fails if physics, rendering, PPO or the ONNX export do not work.
# The code is mounted, not copied: the image stays code-free and you work on your mounted folder.
RUN --mount=type=bind,source=1_Tournament,target=/tmp/t1 cd /tmp/t1 && python tests/smoke_test.py

EXPOSE 8080

CMD ["python", "visualize.py", "--port", "8080"]
