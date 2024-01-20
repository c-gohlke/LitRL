FROM python:3.11

WORKDIR /opt
RUN pip install "litrl[demo]==0.0.11"

COPY ./src /opt/src
COPY ./run.py /opt/run.py

RUN mkdir -p /.cache/torchrl \
    && mkdir -p /.cache/huggingface \
    && chmod -R 777 /.cache/torchrl \
    && chmod -R 777 /.cache/huggingface

# Runtime args
CMD .venv/bin/python run.py