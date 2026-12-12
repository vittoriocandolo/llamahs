# Ubuntu 26.04, pinned by digest so that every build starts from the same image; Dependabot proposes updates.
FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd

RUN ln -snf /usr/share/zoneinfo/Etc/UTC /etc/localtime \
    && echo Etc/UTC >/etc/timezone \
    && DEBIAN_FRONTEND=noninteractive apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git \
    jq \
    python3 \
    ripgrep \
    sqlite3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
