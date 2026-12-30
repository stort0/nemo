// OpenAI-compatible HTTP server for the NemoChonk engine.
#pragma once

#include "engine.hpp"

#include <string>

namespace nemo {

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "nemochonk-nano-95b-a7b";
    int spec_drafts = 3;
    int max_new_default = 0;  // <= 0 means uncapped (bounded by context)
};

bool run_server(Engine& eng, const ServerOptions& opts, std::string& err);

}  // namespace nemo
