#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <memory>
#include <cstdlib>
#include <ctime>
#include <tokenizers_cpp.h>
#include "config.h"
#include "model.h"
#include "chat.h"

std::unique_ptr<tokenizers::Tokenizer> load_tokenizer(const std::string& path) {
    std::ifstream fs(path, std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
    return tokenizers::Tokenizer::FromBlobJSON(data);
}

int main() {
    srand(time(nullptr));
    
    Model model;
    auto tokenizer = load_tokenizer(TOKENIZER_PATH);
    Context ctx;
    model.reset(ctx);

    std::cout << "Enter 'quit' to exit, 'clear' to reset context.\n\n";

    std::string input;
    while (true) {
        std::cout << "\033[1;36mYou:\033[0m ";
        std::getline(std::cin, input);
        if (input == "quit") break;
        
        if (input == "clear") {
            model.reset(ctx);
            std::cout << "Context cleared.\n\n";
            continue;
        }

        std::string prompt = build_prompt(input);
        auto ids = tokenizer->Encode(prompt);
        std::vector<int> input_ids(ids.begin(), ids.end());
        int eos_id = tokenizer->TokenToId("<|im_end|>");

        auto result = model.generate(ctx, input_ids, prompt, eos_id);
        std::string reply = tokenizer->Decode(
            std::vector<int32_t>(ctx.all_tokens.end() - result.token_count, ctx.all_tokens.end()));

        std::cout << "\033[1;32mModel:\033[0m " << reply << " \033[1;33m"
                  << "Tokens:" << result.token_count 
                  << " Time:" << (int)result.time_seconds << "s"
                  << " Mem:" << format_memory(result.memory_bytes)
                  << " Speed:" << (int)(result.token_count / result.time_seconds) << "t/s\033[0m\n\n";
    }

    std::cout << "Done.\n";
    return 0;
}
