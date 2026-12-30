// Mistral 5 / NemoChonk chat prompt formatting, response decoding, and tool-call parsing
// shared by the interactive CLI chat, engine and OpenAI-compatible server.
#pragma once

#include "basalt/program/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nemo {

struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments;   // JSON object text
};

struct ChatToolDef {
    std::string name;
    std::string description;
    std::string parameters_json;   // JSON schema object text (empty: {})
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string name;
    std::string tool_call_id;
    std::vector<ChatToolCall> tool_calls;
};

std::string render_chat_prompt(const std::vector<ChatMessage>& messages,
                               const std::string& reasoning_effort = "high",
                               const std::vector<ChatToolDef>& tools = {},
                               const std::string& json_schema = {});

// Maps client effort spellings (none/minimal/low/medium/high/xhigh/max) to the
// template's low/high/max; returns empty for an unknown value.
std::string normalize_reasoning_effort(const std::string& value);

bool build_chat_tokens(basalt::program::Tokenizer& tok, const std::vector<ChatMessage>& messages,
                       const std::string& reasoning_effort, int64_t context, int max_new,
                       std::vector<int32_t>& tokens, std::vector<ChatMessage>* used, std::string& err,
                       const std::vector<ChatToolDef>& tools = {}, const std::string& suffix = {},
                       const std::string& json_schema = {});

std::string decode_tokens(const basalt::program::Tokenizer& tok, const std::vector<int32_t>& ids,
                          bool include_special = true);

struct ChatToolDelta {
    enum class Kind { Start, Arguments };
    Kind kind = Kind::Start;
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments;
};

struct ChatDelta {
    std::string content;
    std::string reasoning;
    std::vector<ChatToolDelta> tool_deltas;
};

// Incremental parser for the model's text: [THINK]...[/THINK] reasoning,
// [TOOL_CALLS]NAME[ARGS]{json} tool calls, and visible content.
class ChatStreamParser {
public:
    ChatStreamParser() = default;
    ChatStreamParser(const std::vector<ChatToolDef>& tools, bool stream_tools = true);
    // Continues after a prompt suffix such as [TOOL_CALLS] or [TOOL_CALLS]NAME[ARGS].
    void start_forced(const std::string& opening, const std::string& tool_name);
    void feed(const basalt::program::Tokenizer& tok, int32_t id, ChatDelta& out);
    void finish(ChatDelta& out);
    bool done() const { return done_; }
    const std::string& content() const { return content_; }
    const std::string& reasoning() const { return reasoning_; }
    const std::vector<ChatToolCall>& tool_calls() const { return tool_calls_; }

private:
    enum class State { Content, Reasoning, Call };
    State state_ = State::Content;
    bool stream_tools_ = true;
    std::vector<ChatToolDef> tools_;
    std::string buf_;
    std::string content_;
    std::string reasoning_;
    std::vector<ChatToolCall> tool_calls_;
    bool call_started_ = false;
    bool name_done_ = false;
    ChatToolCall call_;
    std::string args_;
    bool in_str_ = false;
    bool esc_ = false;
    bool lead_ = true;
    bool done_ = false;
    bool forced_start_pending_ = false;
    int next_call_index_ = 0;

    void emit(bool is_reasoning, const std::string& bytes, ChatDelta& out);
    void emit_forced_start(ChatDelta& out);
    void end_call(ChatDelta& out);
    int next_call_in(const std::string& text);
    bool step(ChatDelta& out);
};

bool special_token_id(basalt::program::Tokenizer& tok, const char* literal, int32_t& id, std::string& err);

}  // namespace nemo
