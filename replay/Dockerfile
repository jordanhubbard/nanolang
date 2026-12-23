FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends clang-18 binutils build-essential pkg-config libssl-dev libffi-dev libsqlite3-dev libutf8proc-dev libclang-rt-18-dev libreadline-dev python3 ca-certificates git time && ln -s /usr/bin/clang-18 /usr/local/bin/clang
