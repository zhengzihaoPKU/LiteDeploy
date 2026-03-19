#！/bin/bash

mkdir ./deploy/3rdparty

wget -c https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-linux-x64-1.24.4.tgz -O ./deploy/3rdparty/onnxruntime-linux-x64-1.24.4.tgz

tar zxf ./deploy/3rdparty/onnxruntime-linux-x64-1.24.4.tgz -C ./deploy/3rdparty

wget -c https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-linux-x64-gpu-1.24.4.tgz -O ./deploy/3rdparty/onnxruntime-linux-x64-gpu-1.24.4.tgz

tar zxf ./deploy/3rdparty/onnxruntime-linux-x64-gpu-1.24.4.tgz -C ./deploy/3rdparty

git clone --recursive https://github.com/mlc-ai/tokenizers-cpp.git ./deploy/3rdparty/tokenizers-cpp

rm -rf ./deploy/3rdparty/onnxruntime-linux-x64-1.24.4.tgz
rm -rf ./deploy/3rdparty/onnxruntime-linux-x64-gpu-1.24.4.tgz

# 安装cudnn
# wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
# sudo dpkg -i cuda-keyring_1.1-1_all.deb
# sudo apt-get update
# sudo apt-get -y install cudnn