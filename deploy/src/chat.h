#ifndef CHAT_H
#define CHAT_H

#include <string>

std::string build_prompt(const std::string& user_input);
std::string format_memory(size_t bytes);

#endif
