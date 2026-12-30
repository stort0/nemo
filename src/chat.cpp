#include "chat.hpp"

#include "glaze/glaze.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace nemo {

namespace {

using Json = glz::generic;

std::string json_quote(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
                    out += b;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    out += '"';
    return out;
}

// Format compact JSON with Python json.dumps' default separators (", " and ": "),
// outside string literals. The model's template uses Jinja's tojson (that spacing).
std::string spaced_json(const std::string& compact) {
    std::string out;
    out.reserve(compact.size() + 16);
    bool in_str = false, esc = false;
    for (char c : compact) {
        out.push_back(c);
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == ':' || c == ',') out.push_back(' ');
        }
    }
    return out;
}

std::string tool_json(const ChatToolDef& tool) {
    std::string params = tool.parameters_json.empty() ? std::string("{}") : spaced_json(tool.parameters_json);
    return "{\"type\": \"function\", \"function\": {\"name\": " + json_quote(tool.name) +
           ", \"description\": " + json_quote(tool.description) + ", \"parameters\": " + params + "}}";
}

std::string render_tools_block(const std::vector<ChatToolDef>& tools) {
    std::string out = "[AVAILABLE_TOOLS][";
    for (size_t i = 0; i < tools.size(); ++i) {
        if (i) out += ", ";
        out += tool_json(tools[i]);
    }
    out += "][/AVAILABLE_TOOLS]";
    return out;
}

size_t hold_back(const std::string& text, std::initializer_list<const char*> tags) {
    if (text.empty()) return 0;
    size_t best = 0;
    for (const char* tag : tags) {
        const size_t n = std::strlen(tag);
        for (size_t k = 1; k < n && k <= text.size(); ++k) {
            if (text.compare(text.size() - k, k, tag, k) == 0 && k > best) best = k;
        }
    }
    return best;
}

std::string trim_ascii(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && (unsigned char) s[a] <= ' ') ++a;
    while (b > a && (unsigned char) s[b - 1] <= ' ') --b;
    return s.substr(a, b - a);
}

std::string make_call_id() {
    static std::atomic<uint64_t> seq{0};
    uint64_t z = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (++seq * 0x9e3779b97f4a7c15ull);
    auto next = [&]() {
        z += 0x9e3779b97f4a7c15ull;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    char b[40];
    std::snprintf(b, sizeof b, "call_%016llx%08llx", (unsigned long long) next(),
                  (unsigned long long) (next() & 0xffffffffull));
    return b;
}

constexpr const char* kThink = "[THINK]";
constexpr const char* kThinkEnd = "[/THINK]";
constexpr const char* kCall = "[TOOL_CALLS]";
constexpr const char* kArgs = "[ARGS]";
constexpr const char* kEos = "</s>";

}  // namespace

std::string normalize_reasoning_effort(const std::string& value) {
    if (value.empty()) return "high";
    if (value == "none" || value == "off" || value == "minimal" || value == "low") return "low";
    if (value == "medium" || value == "high" || value == "auto") return "high";
    if (value == "xhigh" || value == "max" || value == "maximum") return "max";
    return {};
}

std::string render_chat_prompt(const std::vector<ChatMessage>& messages, const std::string& reasoning_effort,
                               const std::vector<ChatToolDef>& tools, const std::string& json_schema) {
    const std::string effort = normalize_reasoning_effort(reasoning_effort);
    // Matches tokenizer.chat_template in the NemoChonk GGUF/Mistral 5 dialect.
    std::string out = "<s>";
    bool first_user = true;
    bool has_text = false;
    std::vector<ChatToolCall> pending_calls;

    auto content_text = [&](const ChatMessage& m) -> const std::string& { return m.content; };
    // The template's content() macro: a blank line before text already present
    // in the current same-role run, and no separator after a thinking block.
    auto append_content = [&](const std::string& text, bool& text_state) {
        if (text.empty()) return;
        if (text_state) out += "\n\n";
        out += text;
        text_state = true;
    };

    for (size_t i = 0; i < messages.size();) {
        const ChatMessage& m = messages[i];
        if (m.role == "system") {
            has_text = false;
            out += "[SYSTEM_PROMPT]";
            append_content(content_text(m), has_text);
            out += "[/SYSTEM_PROMPT]";
            ++i;
            continue;
        }
        if (m.role == "user") {
            if (first_user) {
                first_user = false;
                if (!tools.empty()) out += render_tools_block(tools);
                out += "[MODEL_SETTINGS]";
                if (!json_schema.empty()) {
                    out += "{\"json_schema\": " + spaced_json(json_schema) +
                           ", \"reasoning_effort\": " + json_quote(effort) + "}";
                } else {
                    out += "{\"reasoning_effort\": " + json_quote(effort) + "}";
                }
                out += "[/MODEL_SETTINGS]";
            }
            has_text = false;
            out += "[INST]";
            while (i < messages.size() && messages[i].role == "user") {
                append_content(content_text(messages[i]), has_text);
                ++i;
            }
            out += "[/INST]";
            continue;
        }
        if (m.role == "assistant") {
            has_text = false;
            pending_calls.clear();
            while (i < messages.size() && messages[i].role == "assistant") {
                const ChatMessage& a = messages[i];
                if (!a.reasoning.empty()) {
                    out += kThink;
                    out += a.reasoning;
                    out += kThinkEnd;
                    has_text = false;
                }
                if (!a.content.empty()) {
                    if (has_text) out += "\n\n";
                    out += a.content;
                    has_text = true;
                }
                for (const auto& c : a.tool_calls) pending_calls.push_back(c);
                ++i;
            }
            for (const auto& c : pending_calls) {
                out += kCall;
                out += c.name;
                out += kArgs;
                out += c.arguments.empty() ? std::string("{}") : c.arguments;
            }
            out += kEos;
            has_text = false;
            continue;
        }
        if (m.role == "tool") {
            const size_t start = i;
            while (i < messages.size() && messages[i].role == "tool") ++i;
            std::vector<bool> emitted(i - start, false);
            // Results matched to the pending assistant tool call ids come first,
            // in call order; unmatched results follow in request order.
            for (const auto& c : pending_calls) {
                if (c.id.empty()) continue;
                for (size_t j = start; j < i; ++j) {
                    if (!emitted[j - start] && messages[j].tool_call_id == c.id) {
                        out += "[TOOL_RESULTS]";
                        out += messages[j].content;
                        out += "[/TOOL_RESULTS]";
                        emitted[j - start] = true;
                        break;
                    }
                }
            }
            for (size_t j = start; j < i; ++j) {
                if (emitted[j - start]) continue;
                out += "[TOOL_RESULTS]";
                out += messages[j].content;
                out += "[/TOOL_RESULTS]";
            }
            pending_calls.clear();
            has_text = false;
            continue;
        }
        ++i;
    }
    return out;
}

bool build_chat_tokens(basalt::program::Tokenizer& tok, const std::vector<ChatMessage>& messages,
                       const std::string& reasoning_effort, int64_t context, int max_new,
                       std::vector<int32_t>& tokens, std::vector<ChatMessage>* used, std::string& err,
                       const std::vector<ChatToolDef>& tools, const std::string& suffix,
                       const std::string& json_schema) {
    if (context <= 1) { err = "context must be greater than 1"; return false; }
    if (normalize_reasoning_effort(reasoning_effort).empty()) {
        err = "reasoning_effort must be low, high or max";
        return false;
    }
    const int64_t reserve = max_new > 0 ? std::min<int64_t>(max_new, context - 1) : 1;
    std::vector<ChatMessage> msgs = messages;
    for (;;) {
        const std::string text = render_chat_prompt(msgs, reasoning_effort, tools, json_schema) + suffix;
        tokens.clear();
        if (!tok.encode(text, true, {}, {}, tokens, err)) return false;
        if ((int64_t) tokens.size() + reserve <= context && (int64_t) tokens.size() + 1 <= context) {
            if (used) *used = msgs;
            return true;
        }
        size_t drop = (!msgs.empty() && msgs[0].role == "system") ? 1 : 0;
        if (drop >= msgs.size()) { err = "prompt does not fit in context"; return false; }
        const bool dropped_assistant = msgs[drop].role == "assistant";
        msgs.erase(msgs.begin() + (ptrdiff_t) drop);
        if (!dropped_assistant && drop < msgs.size() && msgs[drop].role == "assistant")
            msgs.erase(msgs.begin() + (ptrdiff_t) drop);
        while (drop < msgs.size() && msgs[drop].role == "tool")
            msgs.erase(msgs.begin() + (ptrdiff_t) drop);
        if (msgs.empty()) { err = "prompt does not fit in context"; return false; }
    }
}

std::string decode_tokens(const basalt::program::Tokenizer& tok, const std::vector<int32_t>& ids, bool include_special) {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (!include_special && tok.is_special(id)) continue;
        const std::string& b = tok.token_bytes(id);
        if (!b.empty()) out += b;
    }
    return out;
}

ChatStreamParser::ChatStreamParser(const std::vector<ChatToolDef>& tools, bool stream_tools)
    : stream_tools_(stream_tools), tools_(tools) {}

void ChatStreamParser::start_forced(const std::string& opening, const std::string& tool_name) {
    state_ = State::Call;
    name_done_ = false;
    call_started_ = false;
    args_.clear();
    buf_.clear();
    in_str_ = esc_ = false;
    call_ = {};
    const size_t at = opening.find(kArgs);
    if (at != std::string::npos) {
        call_.name = !tool_name.empty() ? tool_name : trim_ascii(opening.substr(std::strlen(kCall), at - std::strlen(kCall)));
        call_.id = make_call_id();
        call_started_ = true;
        name_done_ = true;
        if (stream_tools_) forced_start_pending_ = true;
    } else if (!opening.empty()) {
        const size_t pos = opening.find(kCall);
        if (pos != std::string::npos) buf_ = opening.substr(pos + std::strlen(kCall));
    }
}

void ChatStreamParser::emit_forced_start(ChatDelta& out) {
    if (!forced_start_pending_) return;
    forced_start_pending_ = false;
    if (!stream_tools_) return;
    ChatToolDelta d;
    d.kind = ChatToolDelta::Kind::Start;
    d.index = next_call_index_++;
    d.id = call_.id;
    d.name = call_.name;
    out.tool_deltas.push_back(std::move(d));
}

void ChatStreamParser::emit(bool is_reasoning, const std::string& bytes, ChatDelta& out) {
    if (bytes.empty()) return;
    if (is_reasoning) {
        reasoning_ += bytes;
        out.reasoning += bytes;
    } else {
        content_ += bytes;
        out.content += bytes;
    }
}

void ChatStreamParser::end_call(ChatDelta& out) {
    const std::string raw = trim_ascii(args_);
    const std::string full = raw.empty() ? std::string("{}") : raw;
    Json parsed;
    auto ec = glz::read_json(parsed, full);
    if (!ec && parsed.is_object()) {
        call_.arguments = full;
        tool_calls_.push_back(call_);
    } else {
        emit(false, std::string(kCall) + call_.name + kArgs + raw, out);
    }
    call_ = {};
    call_started_ = false;
    name_done_ = false;
    args_.clear();
    in_str_ = esc_ = false;
}

int ChatStreamParser::next_call_in(const std::string& text) {
    bool in_str = in_str_, esc = esc_;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else if (c == '"') {
            in_str = true;
        } else if (c == '[' && text.compare(i, std::strlen(kCall), kCall) == 0) {
            in_str_ = esc_ = false;
            return (int) i;
        }
    }
    in_str_ = in_str;
    esc_ = esc;
    return -1;
}

bool ChatStreamParser::step(ChatDelta& out) {
    if (buf_.empty()) return false;
    if (state_ == State::Reasoning) {
        const size_t end = buf_.find(kThinkEnd);
        if (end != std::string::npos) {
            emit(true, buf_.substr(0, end), out);
            buf_.erase(0, end + std::strlen(kThinkEnd));
            state_ = State::Content;
            return true;
        }
        const size_t keep = hold_back(buf_, {kThinkEnd});
        if (buf_.size() > keep) {
            emit(true, buf_.substr(0, buf_.size() - keep), out);
            buf_.erase(0, buf_.size() - keep);
        }
        return false;
    }
    if (state_ == State::Content) {
        const size_t think = buf_.find(kThink);
        const size_t call = buf_.find(kCall);
        if (think != std::string::npos && (call == std::string::npos || think < call)) {
            std::string piece = buf_.substr(0, think);
            if (lead_) {
                size_t a = 0;
                while (a < piece.size() && piece[a] == '\n') ++a;
                piece = piece.substr(a);
                if (!piece.empty()) lead_ = false;
            }
            emit(false, piece, out);
            buf_.erase(0, think + std::strlen(kThink));
            state_ = State::Reasoning;
            return true;
        }
        if (call != std::string::npos) {
            std::string piece = buf_.substr(0, call);
            if (lead_) {
                size_t a = 0;
                while (a < piece.size() && piece[a] == '\n') ++a;
                piece = piece.substr(a);
                if (!piece.empty()) lead_ = false;
            }
            emit(false, piece, out);
            buf_.erase(0, call + std::strlen(kCall));
            state_ = State::Call;
            name_done_ = false;
            call_started_ = false;
            call_ = {};
            args_.clear();
            return true;
        }
        const size_t keep = hold_back(buf_, {kThink, kCall, kThinkEnd, kArgs});
        if (buf_.size() > keep) {
            std::string piece = buf_.substr(0, buf_.size() - keep);
            if (lead_) {
                size_t a = 0;
                while (a < piece.size() && piece[a] == '\n') ++a;
                piece = piece.substr(a);
                if (!piece.empty()) lead_ = false;
            }
            emit(false, piece, out);
            buf_.erase(0, buf_.size() - keep);
        }
        return false;
    }
    // State::Call
    if (!name_done_) {
        const size_t at = buf_.find(kArgs);
        if (at == std::string::npos) return false;
        call_.name = trim_ascii(buf_.substr(0, at));
        call_.id = make_call_id();
        call_.arguments.clear();
        call_started_ = true;
        name_done_ = true;
        if (stream_tools_) {
            ChatToolDelta d;
            d.kind = ChatToolDelta::Kind::Start;
            d.index = next_call_index_++;
            d.id = call_.id;
            d.name = call_.name;
            out.tool_deltas.push_back(std::move(d));
        }
        buf_.erase(0, at + std::strlen(kArgs));
        args_.clear();
        in_str_ = esc_ = false;
        return true;
    }
    const int nxt = next_call_in(buf_);
    const size_t keep = nxt >= 0 ? 0 : hold_back(buf_, {kCall, kEos});
    if (buf_.size() <= keep && nxt < 0) return false;
    const std::string piece = nxt >= 0 ? buf_.substr(0, (size_t) nxt) : buf_.substr(0, buf_.size() - keep);
    if (!piece.empty()) {
        args_ += piece;
        if (stream_tools_) {
            ChatToolDelta d;
            d.kind = ChatToolDelta::Kind::Arguments;
            d.index = next_call_index_ - 1;
            d.arguments = piece;
            out.tool_deltas.push_back(std::move(d));
        }
        buf_.erase(0, piece.size());
    }
    if (nxt >= 0) {
        end_call(out);
        buf_.erase(0, std::strlen(kCall));
        return true;
    }
    return false;
}

void ChatStreamParser::feed(const basalt::program::Tokenizer& tok, int32_t id, ChatDelta& out) {
    out.content.clear();
    out.reasoning.clear();
    out.tool_deltas.clear();
    if (done_) return;
    emit_forced_start(out);
    const std::string& b = tok.token_bytes(id);
    if (!b.empty()) buf_ += b;
    while (step(out)) {}
}

void ChatStreamParser::finish(ChatDelta& out) {
    out.content.clear();
    out.reasoning.clear();
    out.tool_deltas.clear();
    if (done_) return;
    emit_forced_start(out);
    while (step(out)) {}
    if (state_ == State::Call) {
        if (name_done_) {
            args_ += buf_;
            buf_.clear();
            end_call(out);
        } else {
            emit(false, std::string(kCall) + buf_, out);
            buf_.clear();
            state_ = State::Content;
        }
    }
    if (!buf_.empty()) {
        emit(state_ == State::Reasoning, buf_, out);
        buf_.clear();
    }
    done_ = true;
}

bool special_token_id(basalt::program::Tokenizer& tok, const char* literal, int32_t& id, std::string& err) {
    std::vector<int32_t> t;
    if (!tok.encode(literal, true, {}, {}, t, err) || t.size() != 1) {
        err = std::string("tokenizer: cannot resolve special token ") + literal;
        return false;
    }
    id = t[0];
    return true;
}

}  // namespace nemo
