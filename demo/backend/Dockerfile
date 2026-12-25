FROM python:3.13

WORKDIR /opt
RUN apt-get update \
    && apt-get install swig -y
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
RUN uv pip install --system --no-cache "litrl[demo, torchrl]~=0.0.27"

COPY ./src /opt/src
COPY ./run.py /opt/run.py

RUN mkdir -p /.cache/torchrl \
    && mkdir -p /.cache/huggingface \
    && chmod -R 777 /.cache/torchrl \
    && chmod -R 777 /.cache/huggingface

# Runtime args
CMD python run.py