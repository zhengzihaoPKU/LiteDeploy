#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include "model.h"

#ifdef USE_CUDA
const char* DEVICE_NAME = "CUDA";
#else
const char* DEVICE_NAME = "CPU";
#endif

Model::Model() : env_(ORT_LOGGING_LEVEL_WARNING, "QwenONNX"),
                 session_(env_, MODEL_PATH.c_str(), Ort::SessionOptions()),
                 memory_info_("Cpu", OrtDeviceAllocator, 0, OrtMemTypeCPU) {
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
#ifdef USE_CUDA
    OrtCUDAProviderOptions cuda_opts;
    cuda_opts.device_id = 0;
    opts.AppendExecutionProvider_CUDA(cuda_opts);
    memory_info_ = Ort::MemoryInfo("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
#endif

    input_names_str_ = get_input_names();
    output_names_str_ = get_output_names();
    for (auto& n : input_names_str_) input_names_.push_back(n.c_str());
    for (auto& n : output_names_str_) output_names_.push_back(n.c_str());

    std::cout << "Model loaded on " << DEVICE_NAME << std::endl;
}

Model::~Model() {}

std::vector<std::string> Model::get_input_names() {
    std::vector<std::string> names = {"input_ids", "attention_mask", "position_ids"};
    for (int i = 0; i < NUM_LAYERS; i++) {
        names.push_back("past_key_values." + std::to_string(i) + ".key");
        names.push_back("past_key_values." + std::to_string(i) + ".value");
    }
    return names;
}

std::vector<std::string> Model::get_output_names() {
    std::vector<std::string> names = {"logits"};
    for (int i = 0; i < NUM_LAYERS; i++) {
        names.push_back("present." + std::to_string(i) + ".key");
        names.push_back("present." + std::to_string(i) + ".value");
    }
    return names;
}

void Model::reset(Context& ctx) {
    std::vector<float> empty_data(0);
    std::vector<int64_t> empty_shape = {1, NUM_KV_HEADS, 0, HEAD_DIM};
    ctx.past_key_values.clear();
    ctx.all_tokens.clear();
    ctx.cur_position = 0;
    for (int i = 0; i < NUM_LAYERS; i++) {
        ctx.past_key_values.push_back(Ort::Value::CreateTensor<float>(
            memory_info_, empty_data.data(), 0, empty_shape.data(), 4));
        ctx.past_key_values.push_back(Ort::Value::CreateTensor<float>(
            memory_info_, empty_data.data(), 0, empty_shape.data(), 4));
    }
}

int64_t Model::sample(const float* logits, size_t vocab_size) {
    float max_logit = logits[0];
    for (size_t i = 1; i < vocab_size; i++)
        if (logits[i] > max_logit) max_logit = logits[i];

    float sum = 0.0f;
    std::vector<float> exp_logits(vocab_size);
    for (size_t i = 0; i < vocab_size; i++) {
        exp_logits[i] = std::exp((logits[i] - max_logit) / TEMPERATURE);
        sum += exp_logits[i];
    }

    float r = (float)rand() / RAND_MAX * sum;
    float cumsum = 0.0f;
    for (size_t i = 0; i < vocab_size; i++) {
        cumsum += exp_logits[i];
        if (cumsum >= r) return i;
    }
    return vocab_size - 1;
}

GenerationResult Model::generate(Context& ctx, const std::vector<int>& input_ids,
                                const std::string& prompt, int eos_id) {
    auto start = std::chrono::high_resolution_clock::now();

    for (int64_t id : input_ids) {
        step(ctx, id);
    }

    std::vector<int32_t> generated;
    int token_count = 0;
    int64_t last_token = input_ids.back();

    for (int i = 0; i < MAX_NEW_TOKENS; i++) {
        last_token = step(ctx, last_token);

        if (last_token == eos_id) break;

        ctx.all_tokens.push_back(last_token);
        generated.push_back(static_cast<int32_t>(last_token));
        token_count++;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double time_sec = std::chrono::duration<double>(end - start).count();

    size_t mem_bytes = 0;
    for (auto& v : ctx.past_key_values) {
        auto shape = v.GetTensorTypeAndShapeInfo().GetShape();
        size_t elements = 1;
        for (auto d : shape) elements *= d;
        mem_bytes += elements * sizeof(float);
    }

    return {"", token_count, time_sec, mem_bytes};
}

int64_t Model::step(Context& ctx, int64_t input_id) {
    std::vector<int64_t> shape = {1, 1};
    int64_t attention_val = 1;

    Ort::Value input_ids = Ort::Value::CreateTensor<int64_t>(
        memory_info_, &input_id, 1, shape.data(), 2);
    Ort::Value attention_mask = Ort::Value::CreateTensor<int64_t>(
        memory_info_, &attention_val, 1, shape.data(), 2);
    Ort::Value position_ids = Ort::Value::CreateTensor<int64_t>(
        memory_info_, &ctx.cur_position, 1, shape.data(), 2);

    std::vector<Ort::Value> inputs;
    inputs.reserve(3 + ctx.past_key_values.size());
    inputs.push_back(std::move(input_ids));
    inputs.push_back(std::move(attention_mask));
    inputs.push_back(std::move(position_ids));
    for (auto& pv : ctx.past_key_values) inputs.push_back(std::move(pv));

    auto outputs = session_.Run(Ort::RunOptions{nullptr},
        input_names_.data(), inputs.data(), input_names_.size(),
        output_names_.data(), output_names_.size());

    float* logits = outputs[0].GetTensorMutableData<float>();
    size_t vocab_size = outputs[0].GetTensorTypeAndShapeInfo().GetShape()[2];
    int64_t new_token = sample(logits, vocab_size);

    std::vector<Ort::Value> new_kv;
    for (int i = 0; i < NUM_LAYERS; i++) {
        new_kv.push_back(std::move(outputs[i * 2 + 1]));
        new_kv.push_back(std::move(outputs[i * 2 + 2]));
    }

    ctx.past_key_values = std::move(new_kv);
    ctx.cur_position++;

    return new_token;
}
