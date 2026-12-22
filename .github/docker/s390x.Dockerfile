FROM ubuntu:26.04

# The project uses conda-forge, which has no s390x builds of Python or NumPy.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-installer python3-numpy python3-msgpack python3-networkx python3-pytest-xdist \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -c 'import sys; assert sys.byteorder == "big"'

WORKDIR /project
