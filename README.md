# LiteDeploy
Pure C++ Inference Engine for LLM. We use tokenizers-cpp as tokenizers and ONNX-Runtime as Model.

## Start

Step 1: Install Toolchain

```
bash scripts/rust_toolchain.cpp
```

Step 2: Download the model

```
bash scripts/hf_download.py
```

Step 3: Download 3rdparty

```
bash scripts/deploy.sh 
```

Step 4: Compile the Project

```
cd deploy/
mkdir build
cd build
# if use CPU
cmake -DUSE_CUDA=OFF .. && make -j8
# if use GPU (need to install cudnn)
cmake -DUSE_CUDA=ON .. && make -j8
```

Step 5: Run

```
./QwenDeploy
```

## Note
**Q1: Why need rust toolchain？**

Tokenizers-cpp needs rust compiler

**Q2: How to get ONNX model?**

You can use ONNX models which are uploaded to Huggingface Hub. And you can also convert by yourself.

## Example
...