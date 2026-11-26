FROM mcr.microsoft.com/devcontainers/python:3.14-bookworm

RUN set -ex; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        sox \
        libsox-fmt-all \
    ; \
    rm -rf /var/lib/apt/lists/*


RUN useradd -m -s /bin/bash opencode

USER opencode
RUN curl -fsSL https://opencode.ai/v2/install | bash
USER root

RUN echo "vscode ALL=(opencode) NOPASSWD: ALL" > /etc/sudoers.d/vscode-agent \
    && chmod 440 /etc/sudoers.d/vscode-agent

COPY --chmod=755 .devcontainer/setup-agent.sh /usr/local/bin/setup-agent.sh
