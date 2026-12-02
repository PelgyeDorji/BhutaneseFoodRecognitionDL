# Training environment: TensorFlow with NVIDIA GPU support, plus the notebook's extra packages.
# Used because native-Windows TensorFlow has no GPU support (and its DLLs can be blocked by
# Smart App Control). Docker Desktop passes the GPU through WSL2.
FROM tensorflow/tensorflow:latest-gpu

# The base image's own cuDNN fails to initialise, so install the CUDA/cuDNN libraries that match
# this exact TensorFlow build from pip (the officially supported route).
RUN pip install --no-cache-dir "tensorflow[and-cuda]==$(python -c 'import tensorflow as t; print(t.__version__)' 2>/dev/null)"

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /workspace/model/notebooks
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
