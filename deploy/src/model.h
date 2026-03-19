#ifndef MODEL_H
#define MODEL_H

#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "config.h"

struct Context {
    std::vector<Ort::Value> past_key_values;
    std::vector<int64_t> all_tokens;
    int64_t cur_position = 0;
};

struct GenerationResult {
    std::string reply;
    int token_count;
    double time_seconds;
    size_t memory_bytes;
};

class Model {
public:
    Model();
    ~Model();
    void reset(Context& ctx);
    GenerationResult generate(Context& ctx, const std::vector<int>& input_ids,
                              const std::string& prompt, int eos_id);
    int64_t step(Context& ctx, int64_t input_id);

private:
    int64_t sample(const float* logits, size_t vocab_size);
    std::vector<std::string> get_input_names();
    std::vector<std::string> get_output_names();

    Ort::Env env_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;
    std::vector<std::string> input_names_str_;
    std::vector<std::string> output_names_str_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
};

#endif
