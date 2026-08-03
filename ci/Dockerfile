FROM ubuntu:22.04 AS builder

WORKDIR /tmp

ARG http_proxy
ARG https_proxy

RUN http_proxy=$http_proxy https_proxy=$https_proxy \
        DEBIAN_FRONTEND=noninteractive \
        apt-get update -y \
    && http_proxy=$http_proxy https_proxy=$https_proxy \
        DEBIAN_FRONTEND=noninteractive \
        apt-get install -y --no-install-recommends \
        unzip curl ca-certificates build-essential cmake \
        zlib1g-dev clang lld ccache openssl libssl-dev pkg-config \
        python3.11 python3.11-dev libnuma-dev git \
    && rm -rf /var/cache/apt/* /var/lib/apt/lists/* \
    && update-ca-certificates

RUN ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python

RUN curl -L -k -x "${http_proxy}" \
        https://bootstrap.pypa.io/get-pip.py | python3

RUN curl -L -k -x "${http_proxy}" \
        -o Ascend-cann-toolkit_9.1.0-beta.3_linux-x86_64.run \
        "https://cmc-nkg-artifactory.cmc.tools.huawei.com/artifactory/cmc-software-release/CANN/CANN%209/CANN%209.1.T6.B010/run/x86_64-linux/Ascend-cann-toolkit_9.1.0-beta.3_linux-x86_64.run" \
    && curl -L -k -x "${http_proxy}" \
        -o Ascend-cann-950-ops_9.1.0-beta.3_linux-x86_64.run \
        "https://cmc-nkg-artifactory.cmc.tools.huawei.com/artifactory/cmc-software-release/CANN/CANN%209/CANN%209.1.T6.B010/run/x86_64-linux/Ascend-cann-950-ops_9.1.0-beta.3_linux-x86_64.run" \
    && curl -L -k -x "${http_proxy}" \
        -o Ascend-cann-nnal_9.1.0-beta.3_linux-x86_64.run \
        "https://cmc-nkg-artifactory.cmc.tools.huawei.com/artifactory/cmc-software-release/CANN/CANN%209/CANN%209.1.T6.B010/run/x86_64-linux/Ascend-cann-nnal_9.1.0-beta.3_linux-x86_64.run" \
    && chmod +x *.run \
    && ./Ascend-cann-toolkit_9.1.0-beta.3_linux-x86_64.run \
        --full --quiet --install-path=/usr/local/Ascend \
    && . /usr/local/Ascend/cann/set_env.sh \
    && ./Ascend-cann-950-ops_9.1.0-beta.3_linux-x86_64.run \
        --install --quiet --install-path=/usr/local/Ascend \
    && ./Ascend-cann-nnal_9.1.0-beta.3_linux-x86_64.run \
        --install --quiet --install-path=/usr/local/Ascend \
    && rm -f *.run

RUN curl -L -k -x "${http_proxy}" \
        -o shmem_v1.5.0.zip \
        https://raw.gitcode.com/cann/shmem/archive/refs/heads/v1.5.0.zip \
    && unzip -q shmem_v1.5.0.zip \
    && cd shmem-release-v1.5.0 \
    && . /usr/local/Ascend/cann/set_env.sh \
    && bash scripts/build.sh -soc_type Ascend950 \
    && cd install/x86_64 \
    && chmod +x SHMEM_1.0.0_linux-x86_64.run \
    && ./SHMEM_1.0.0_linux-x86_64.run --install \
    && cd /tmp \
    && rm -rf /tmp/*

RUN curl -L -k -x "${http_proxy}" \
        -o torch-2.10.0+cpu-cp311-cp311-manylinux_2_28_x86_64.whl \
        "https://download.pytorch.org/whl/cpu/torch-2.10.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl" \
    && python3 -m pip install --no-cache-dir torch-2.10.0+cpu-cp311-cp311-manylinux_2_28_x86_64.whl \
    && rm -rf /tmp/*

RUN curl -L -k -x "${http_proxy}" \
        -o torch_npu-2.10.0.post3-cp311-cp311-manylinux_2_28_x86_64.whl \
        "https://gitcode.com/Ascend/pytorch/releases/download/v26.1.0-beta.2-pytorch2.10.0/torch_npu-2.10.0.post3-cp311-cp311-manylinux_2_28_x86_64.whl" \
    && python3 -m pip install --no-cache-dir torch_npu-2.10.0.post3-cp311-cp311-manylinux_2_28_x86_64.whl \
    && rm -rf /tmp/*

RUN python3 -m pip install --no-cache-dir \
        --trusted-host mirrors.tools.huawei.com \
        -i http://mirrors.tools.huawei.com/pypi/simple \
        wheel pybind11 pyyaml decorator scipy attrs psutil \
    && rm -rf ~/.cache/pip


FROM ubuntu:22.04

ARG http_proxy
ARG https_proxy

RUN http_proxy=$http_proxy https_proxy=$https_proxy \
        DEBIAN_FRONTEND=noninteractive \
        apt-get update -y \
    && http_proxy=$http_proxy https_proxy=$https_proxy \
        DEBIAN_FRONTEND=noninteractive \
        apt-get install -y --no-install-recommends \
        unzip build-essential cmake vim wget curl net-tools zlib1g-dev \
        lld clang locales ccache openssl libssl-dev pkg-config \
        libgl1-mesa-glx libgl1-mesa-dri ca-certificates \
        python3.11 python3.11-dev python3.11-venv \
        libsqlite3-dev git jq libnuma-dev bc sshpass \
    && rm -rf /var/cache/apt/* /var/lib/apt/lists/* \
    && update-ca-certificates \
    && locale-gen en_US.UTF-8

ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

RUN ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python

COPY --from=builder /usr/local/Ascend /usr/local/Ascend
COPY --from=builder /etc/Ascend /etc/Ascend
COPY --from=builder /usr/local/lib/python3.11/dist-packages /usr/local/lib/python3.11/dist-packages

WORKDIR /workspace

RUN printf '%s\n' \
    'if [ -z "$ASCEND_HOME_PATH" ]; then' \
    '    source /usr/local/Ascend/cann/set_env.sh' \
    '    source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh' \
    '    source /usr/local/Ascend/nnal/atb/set_env.sh' \
    '    source /usr/local/Ascend/shmem/latest/set_env.sh' \
    'fi' > /etc/profile.d/ascend.sh

RUN echo "source /etc/profile.d/ascend.sh" >> /etc/bash.bashrc

ENTRYPOINT []
CMD ["/bin/bash"]