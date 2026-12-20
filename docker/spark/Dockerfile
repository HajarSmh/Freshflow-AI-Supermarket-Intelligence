
FROM apache/spark:3.5.3-python3

USER root

# =====================================================
# JARS JAVA : Delta Lake, MinIO, Kafka, PostgreSQL
# =====================================================

ADD https://repo1.maven.org/maven2/io/delta/delta-spark_2.12/3.2.0/delta-spark_2.12-3.2.0.jar /opt/spark/jars/
ADD https://repo1.maven.org/maven2/io/delta/delta-storage/3.2.0/delta-storage-3.2.0.jar /opt/spark/jars/

ADD https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar /opt/spark/jars/
ADD https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar /opt/spark/jars/

ADD https://repo1.maven.org/maven2/org/apache/spark/spark-sql-kafka-0-10_2.12/3.5.3/spark-sql-kafka-0-10_2.12-3.5.3.jar /opt/spark/jars/
ADD https://repo1.maven.org/maven2/org/apache/spark/spark-token-provider-kafka-0-10_2.12/3.5.3/spark-token-provider-kafka-0-10_2.12-3.5.3.jar /opt/spark/jars/
ADD https://repo1.maven.org/maven2/org/apache/kafka/kafka-clients/3.4.1/kafka-clients-3.4.1.jar /opt/spark/jars/
ADD https://repo1.maven.org/maven2/org/apache/commons/commons-pool2/2.11.1/commons-pool2-2.11.1.jar /opt/spark/jars/

ADD https://repo1.maven.org/maven2/org/postgresql/postgresql/42.7.4/postgresql-42.7.4.jar /opt/spark/jars/

RUN chmod -R a+r /opt/spark/jars

# =====================================================
# PYTHON DEPENDENCIES — COMPATIBLE PYTHON 3.8
# =====================================================

RUN python3 -m pip install --no-cache-dir --upgrade \
    "pip<25" setuptools wheel

# Jupyter
RUN python3 -m pip install --no-cache-dir "notebook<7"

# Data engineering
RUN python3 -m pip install --no-cache-dir \
    "numpy==1.24.4" \
    "pandas==2.0.3" \
    "pyarrow==15.0.2" \
    "delta-spark==3.2.0" \
    "kafka-python==2.0.2" \
    "boto3"

# ML and validation
RUN python3 -m pip install --no-cache-dir \
    "mlflow==2.13.2" \
    "great-expectations==0.18.19"

# =====================================================
# ENVIRONMENT
# =====================================================

ENV PYTHONPATH=/opt/freshflow/src

USER spark