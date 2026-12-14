# syntax=docker/dockerfile:1
# Build from the repository root; the source checkout is mounted at runtime.
ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ARG USER_UID=1000
ARG USER_GID=1000
COPY .devcontainer/scripts/ /usr/local/share/clumsy-dev/
COPY .devcontainer/sshd_config /usr/local/share/clumsy-dev/sshd_config
RUN bash /usr/local/share/clumsy-dev/install-system.sh cpu 7.2.4 "$USER_UID" "$USER_GID"

ARG INSTALL_TEST_REFERENCES=false
COPY tools/install-test-references.sh tools/test-reference-requirements.txt /usr/local/share/clumsy-dev/
RUN case "$INSTALL_TEST_REFERENCES" in \
        true) bash /usr/local/share/clumsy-dev/install-test-references.sh cpu /opt/clumsy-test-references ;; \
        false) ;; \
        *) echo "INSTALL_TEST_REFERENCES must be true or false" >&2; exit 1 ;; \
    esac

ENV CARGO_HOME=/home/ubuntu/.cargo \
    RUSTUP_HOME=/home/ubuntu/.rustup \
    LANG=C.UTF-8
ENV PATH="/home/ubuntu/.cargo/bin:${PATH}"
ENV TABLEGEN_230_PREFIX=/usr/lib/llvm-23 \
    LIBCLANG_PATH=/usr/lib/llvm-23/lib \
    LLVM_CONFIG=/usr/lib/llvm-23/bin/llvm-config
ENV PATH="/usr/lib/llvm-23/bin:${PATH}"

# Put the pin after system packages so release toolchain updates reuse that layer.
COPY rust-toolchain.toml /usr/local/share/clumsy-dev/rust-toolchain.toml
USER ubuntu
RUN bash /usr/local/share/clumsy-dev/install-rust.sh cpu /usr/local/share/clumsy-dev/rust-toolchain.toml

# Reuse optimized workspace compilation after edits in the development container.
ENV CARGO_PROFILE_RELEASE_INCREMENTAL=true

# The entrypoint sets device groups, then runs the command as ubuntu.
USER root
WORKDIR /workspaces/clumsy-tensor
ENTRYPOINT ["/usr/local/bin/clumsy-dev-entrypoint"]
CMD ["sleep", "infinity"]
