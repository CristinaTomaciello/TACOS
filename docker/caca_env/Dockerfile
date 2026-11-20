FROM pytorch/pytorch:1.7.1-cuda11.0-cudnn8-devel
RUN pip install --no-cache-dir jsonnet==0.17.0 scipy==1.5.4 scikit-learn==0.24.2 matplotlib==3.3.4 && \
    pip install --no-cache-dir allennlp==1.3.0 && \
    pip install --no-cache-dir transformers==4.3.3 sentencepiece==0.1.95
RUN pip install --no-cache-dir packaging==20.9
RUN pip install --no-cache-dir https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-2.3.1/en_core_web_sm-2.3.1.tar.gz
RUN python -m nltk.downloader -d /usr/local/share/nltk_data stopwords punkt punkt_tab averaged_perceptron_tagger averaged_perceptron_tagger_eng
RUN pip install --no-cache-dir transformers==4.5.1
