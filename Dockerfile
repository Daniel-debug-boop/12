# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# AIVoice - CPU-first real-time voice pipeline
#
# Build (models baked in, default):
#   docker build -t aivoice .
# Build slim (models fetched on first start into /data):
#   docker build --build-arg WITH_MODELS=0 -t aivoice .
# Opt into the ~5-20 min llama.cpp source build for accurate rewrites:
#   docker build --build-arg LLM=1 -t aivoice .
#
# Run with host audio (physical mic + virtual mic on the host's PulseAudio):
#   docker run --rm -it \
#     --device /dev/snd --group-add="$(getent group audio | cut -d: -f3)" \
#     -v "/run/user/$(id -u)/pulse:/run/user/$(id -u)/pulse" \
#     -e "PULSE_SERVER=unix:/run/user/$(id -u)/pulse/native" \
#     -v aivoice-data:/data \
#     aivoice
#
# Headless (WAV in, TTS WAV out - no audio hardware needed). The entrypoint
# already execs `aivoice`, so pass the subcommand, not the program name:
#   docker run --rm -v aivoice-data:/data \
#     aivoice once /data/in.wav -o /data/out.wav
#
# LICENSING: this image bundles piper-tts (GPL-3.0-or-later) and the Gemma 3
# weights (Gemma Terms of Use). Distributing the image therefore carries the
# obligations in NOTICE and docs/LEGAL.md. The image ships both files.
# ---------------------------------------------------------------------------
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG WITH_MODELS=1
ARG LLM=0

ENV PYTHONUNBUFFERED=1 \
    AIVOICE_ROOT=/data \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# System packages: Python 3.12, build tools, PortAudio, PulseAudio client, TTS.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip ca-certificates curl \
        build-essential cmake pkg-config \
        portaudio19-dev libsndfile1 \
        pulseaudio pulseaudio-utils alsa-utils \
        espeak-ng sox ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# The entrypoint must live at the path ENTRYPOINT names. `COPY . .` only puts it
# in /app, so install it explicitly and make it executable.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod 0755 /usr/local/bin/docker-entrypoint.sh

# Reproducible install: the lock pins the full runtime closure, including the
# optional GPL TTS engine; --no-deps then installs only the project itself.
RUN python3.12 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir -U pip wheel && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.lock && \
    /opt/venv/bin/pip install --no-cache-dir --no-deps . && \
    rm -rf /app/build /app/aivoice.egg-info

# llama-cpp-python is optional and may take 5-20 minutes to build from source.
RUN if [ "$LLM" = "1" ]; then \
      CMAKE_ARGS="-DGGML_NATIVE=ON" MAKEFLAGS="-j$(nproc)" \
      /opt/venv/bin/pip install --no-cache-dir "llama-cpp-python==0.3.38"; \
    fi

ENV PATH="/opt/venv/bin:$PATH"

# Default model weights, baked into the image layer (not the volume) so a fresh
# /data volume does not shadow them. The entrypoint moves them into /data on
# first start. Slim images leave this out and download on first start instead.
RUN if [ "$WITH_MODELS" = "1" ]; then AIVOICE_ROOT=/opt/models aivoice download; fi

# Non-root runtime. /data is created here so a fresh named volume inherits the
# unprivileged ownership and the entrypoint can install baked-in models.
RUN useradd --create-home --uid 10001 aivoice && \
    mkdir -p /data /opt/models && \
    chown -R aivoice:aivoice /data /opt/models /app

USER aivoice

VOLUME ["/data"]

HEALTHCHECK --interval=60s --timeout=25s --start-period=180s --retries=3 \
    CMD ["aivoice", "doctor", "--json"]

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["run", "--profile", "fast_call"]
