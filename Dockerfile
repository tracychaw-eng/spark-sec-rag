FROM apache/spark:4.0.0-scala2.13-java17-python3-ubuntu

USER root
WORKDIR /opt/spark/work-dir

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

USER spark
