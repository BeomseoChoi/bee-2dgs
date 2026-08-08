FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ARG HOST_UID=1000
ARG HOST_GID=1000

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    ninja-build \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Register the runtime host UID/GID when they do not already exist so shell
# tools such as `id` and `groups` can resolve numeric identities cleanly.
RUN if ! getent group "${HOST_GID}" >/dev/null 2>&1; then \
      groupadd --gid "${HOST_GID}" research-host; \
    fi && \
    if ! getent passwd "${HOST_UID}" >/dev/null 2>&1; then \
      useradd --uid "${HOST_UID}" --gid "${HOST_GID}" --no-create-home research-host; \
    fi

WORKDIR /workspace

ENV VIRTUAL_ENV=/tmp/.venv \
    HOME=/tmp/research-home \
    XDG_CACHE_HOME=/tmp/research-home/.cache \
    PIP_CACHE_DIR=/tmp/research-home/.cache/pip \
    TORCH_EXTENSIONS_DIR=/tmp/research-home/.cache/torch_extensions
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

RUN python3 -m venv "${VIRTUAL_ENV}" && \
    "${VIRTUAL_ENV}/bin/python" -m pip install --upgrade pip setuptools wheel && \
    "${VIRTUAL_ENV}/bin/python" -m pip install \
      torch==2.11.0 torchvision==0.26.0 \
      --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt /tmp/requirements.txt
RUN "${VIRTUAL_ENV}/bin/python" -m pip install -r /tmp/requirements.txt && \
    rm -f /tmp/requirements.txt && \
    mkdir -p "${HOME}" "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" && \
    chown -R "${HOST_UID}:${HOST_GID}" "${VIRTUAL_ENV}" "${HOME}" && \
    chmod -R u+rwX "${VIRTUAL_ENV}" "${HOME}"

RUN printf '%s\n' \
      '# The project venv is already selected through VIRTUAL_ENV + PATH.' \
      'activate() {' \
      '  source "${VIRTUAL_ENV}/bin/activate"' \
      '}' \
      > "${HOME}/.bashrc" && \
    chown "${HOST_UID}:${HOST_GID}" "${HOME}/.bashrc"

CMD ["bash"]
