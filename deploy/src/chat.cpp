#include <sstream>
#include <iomanip>
#include "chat.h"

std::string build_prompt(const std::string& user_input) {
    return "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
           "<|im_start|>user\n" + user_input + "<|im_end|>\n"
           "<|im_start|>assistant\n";
}

std::string format_memory(size_t bytes) {
    std::ostringstream oss;
    if (bytes < 1024) {
        oss << bytes << " B";
    } else if (bytes < 1024 * 1024) {
        oss << std::fixed << std::setprecision(2) << bytes / 1024.0 << " KB";
    } else {
        oss << std::fixed << std::setprecision(2) << bytes / (1024.0 * 1024.0) << " MB";
    }
    return oss.str();
}
