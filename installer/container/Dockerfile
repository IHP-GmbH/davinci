# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# Davinci in one image. Build from an unpacked release bundle (the folder
# holding install.sh, installer/ and wheels/):
#
#     docker build -f installer/container/Dockerfile -t davinci:<version> .
#     docker run --rm davinci:<version>          # prints the Davinci version
#
# A rule deck goes into a derived image from its own checkout, e.g.
#
#     FROM davinci:<version>
#     COPY davinci_IHP_PDK /tmp/deck
#     RUN /opt/davinci/bin/python -I -m pip install --no-deps /tmp/deck && rm -rf /tmp/deck
#
# An image runs on other machines: a source build in it targets any x86-64
# CPU (--march generic); a bundle's wheels are generic already.
#
# The image runs on the CPU (no optional run-time). For the GPU's OpenCL
# lane build with --build-arg RUNTIMES=system (the OpenCL ICD loader) and run
# with the GPU passed in (NVIDIA: --gpus all; the NVIDIA container toolkit
# supplies the driver's libraries at run time). Without a GPU driver the
# engine stays on the host.
FROM debian:12-slim

ARG RUNTIMES=skip

COPY . /tmp/davinci-bundle
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl python3 \
 && /tmp/davinci-bundle/install.sh --mode root --yes --prefix /opt/davinci \
        --runtimes "$RUNTIMES" --march generic \
 && rm -rf /tmp/davinci-bundle /var/lib/apt/lists/* /root/.cache

ENV PATH=/opt/davinci/bin:$PATH
WORKDIR /work
CMD ["python", "-c", "import davinci; print('davinci', davinci.__version__)"]
