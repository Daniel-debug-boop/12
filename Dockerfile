# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# AIVoice - CPU-first real-time voice pipeline
#
# Build (models baked in, default):
#   docker build -t aivoice .
# Build slim (models fetched on first start into /data):
#   docker build --build-arg WITH_MODELS=0 -t aivoice .
# Skip the ~20 min llama.cpp source build (grammar stage off):
#   docker build --build-arg LLM=0 -t aivoice .
#
# Run with host audio (physical mic + virtual mic on the host's PulseAudio):
#   docker run --rm -it \
#     --device /dev/snd --group-add="$(id -g audio)" \
#     -v "/run/user/$(id -u)/pulse:/run/user/$(id -u)/pulse" \
#     -e "PULSE_SERVER=unix:/run/user/$(id -u)/pulse/native" \
#     -v aivoice-data:/data \
#     aivoice
#
# Headless (WAV in, TTS WAV out - no audio hardware needed):
#   docker run --rm -v aivoice-data:/data \
#     aivoice aivoice once /data/in.wav -o /data/out.wav
# ---------------------------------------------------------------------------
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG WITH_MODELS=1
ARG LLM=1

ENV PYTHONUNBUFFERED=1 \
    AIVOICE_ROOT=/data \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System packages: Python 3.12, build tools, PortAudio, PulseAudio client, TTS fallback.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip ca-certificates curl \
        build-essential cmake pkg-config \
        portaudio19-dev libsndfile1 \
        pulseaudio pulseaudio-utils alsa-utils \
        espeak-ng sox ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN python3.12 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir -U pip wheel && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.txt && \
    /opt/venv/bin/pip install --no-cache-dir .

# llama-cpp-python has no prebuilt wheel new enough for Gemma 3 (needs the
# `gemma3` arch, first in v0.3.20+); build once at image-build time.
RUN if [ "$LLM" = "1" ]; then \
      CMAKE_ARGS="-DGGML_NATIVE=ON" MAKEFLAGS="-j$(nproc)" \
      /opt/venv/bin/pip install --no-cache-dir "llama-cpp-python==0.3.38"; \
    fi

ENV PATH="/opt/venv/bin:$PATH"

# ~1.24 GB of verified model weights, baked into the image layer (not the
# volume) so a fresh /data volume does not shadow them. The entrypoint moves
# them into /data on first start. Slim images leave this out and download
# on first start instead.
RUN if [ "$WITH_MODELS" = "1" ]; then AIVOICE_ROOT=/opt/models aivoice download; fi

VOLUME ["/data"]
ENTRYPOINT ["/docker-entrypoint.sh"]
CMD ["run"]