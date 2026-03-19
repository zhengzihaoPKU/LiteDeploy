#！/bin/bash

mkdir ./deploy/3rdparty

wget -c https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-linux-x64-1.24.4.tgz -O ./deploy/3rdparty/onnxruntime-linux-x64-1.24.4.tgz

tar zxf ./deploy/3rdparty/onnxruntime-linux-x64-1.24.4.tgz -C ./deploy/3rdparty

wget -c https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-linux-x64-gpu-1.24.4.tgz -O ./deploy/3rdparty/onnxruntime-linux-x64-gpu-1.24.4.tgz

tar zxf ./deploy/3rdparty/onnxruntime-linux-x64-gpu-1.24.4.tgz -C ./deploy/3rdparty

git clone --recursive https://github.com/mlc-ai/tokenizers-cpp.git ./deploy/3rdparty/tokenizers-cpp

rm -rf ./deploy/3rdparty/onnxruntime-linux-x64-1.24.4.tgz
rm -rf ./deploy/3rdparty/onnxruntime-linux-x64-gpu-1.24.4.tgz