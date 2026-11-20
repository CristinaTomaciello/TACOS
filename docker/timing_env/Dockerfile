
FROM python:3.11-slim
ENV PIP_ROOT_USER_ACTION=ignore
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-cache-dir "gliner2[local]==2.0.0" pytorch-crf && \
    pip install --no-cache-dir transformers==4.49.0
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
