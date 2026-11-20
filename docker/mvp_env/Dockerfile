FROM python:3.8-slim
RUN pip install --no-cache-dir torch==1.12.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116 && \
    pip install --no-cache-dir transformers==4.14.1 sentencepiece==0.1.99 numpy==1.24.3 pandas==1.5.3 \
        pytorch_lightning==1.9.5 tqdm==4.65.0 typing-extensions==4.6.2
