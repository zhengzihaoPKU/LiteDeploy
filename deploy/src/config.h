#ifndef CONFIG_H
#define CONFIG_H

#include <string>

const std::string MODEL_PATH = "/home/zihao/LiteDeploy/models/onnx/model.onnx";
const std::string TOKENIZER_PATH = "/home/zihao/LiteDeploy/models/tokenizer.json";

const int NUM_LAYERS = 24;
const int NUM_KV_HEADS = 2;
const int HEAD_DIM = 64;
const int MAX_NEW_TOKENS = 100;
const float TEMPERATURE = 0.7f;

#endif
