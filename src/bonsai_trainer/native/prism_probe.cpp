// Independent forward and tokenizer oracle using the Prism llama C API.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Session {
    Session() { llama_backend_init(); }
    ~Session() { llama_backend_free(); }
};

int main(int argc, char ** argv) {
    try {
        if (argc < 5) {
            throw std::runtime_error("usage: prism_probe model gpu_layers output [--lora path] logits|nll < tokens OR model 0 tokenize text");
        }
        const Session session;
        auto params = llama_model_default_params();
        params.n_gpu_layers = std::stoi(argv[2]);
        params.vocab_only = std::string(argv[3]) == "tokenize";
        params.check_tensors = !params.vocab_only;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        if (!model) { throw std::runtime_error("model load failed"); }
        const auto * vocab = llama_model_get_vocab(model.get());
        const int n_vocab = llama_vocab_n_tokens(vocab);
        if (params.vocab_only) {
            const std::string input = argv[4];
            std::vector<llama_token> ids(input.size() + 16);
            const int n = llama_tokenize(vocab, input.data(), input.size(), ids.data(), ids.size(), false, true);
            if (n < 0) { throw std::runtime_error("tokenization failed"); }
            for (int i = 0; i < n; ++i) { std::cout << ids[i] << ' '; }
            std::cout << '\n';
            return 0;
        }
        const bool use_lora = std::string(argv[4]) == "--lora";
        const int first = use_lora ? 6 : 4;
        if (argc != first + 1) { throw std::runtime_error("missing output mode"); }
        const bool nll = std::string(argv[first]) == "nll";
        if (!nll && std::string(argv[first]) != "logits") { throw std::runtime_error("invalid output mode"); }
        std::vector<llama_token> ids;
        for (llama_token id; std::cin >> id;) {
            if (id < 0 || id >= n_vocab) { throw std::runtime_error("token outside vocabulary"); }
            ids.push_back(id);
        }
        if (!std::cin.eof() || ids.empty()) { throw std::runtime_error("invalid token IDs"); }
        const int n = static_cast<int>(ids.size());
        const int chunk = std::min(n, 256);
        // The model owns the loaded adapter.
        llama_adapter_lora * adapter = nullptr;
        if (use_lora) {
            adapter = llama_adapter_lora_init(model.get(), argv[5]);
            if (!adapter) { throw std::runtime_error("LoRA load failed"); }
        }
        auto context_params = llama_context_default_params();
        context_params.n_ctx = std::max(256, n);
        context_params.n_batch = chunk;
        context_params.n_ubatch = chunk;
        context_params.n_threads = 8;
        context_params.n_threads_batch = 8;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), context_params), llama_free);
        if (!ctx) { throw std::runtime_error("context creation failed"); }
        float scale = 1.0f;
        if (adapter && llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale) != 0) {
            throw std::runtime_error("LoRA activation failed");
        }
        llama_batch batch = llama_batch_init(n, 0, 1);
        std::ofstream result(argv[3], std::ios::binary);
        if (!result) { llama_batch_free(batch); throw std::runtime_error("cannot open logits output"); }
        for (int i = 0; i < n; ++i) {
            batch.token[i] = ids[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = true;
        }

        // Prefill and then use the same live context for three decode calls.
        const int prefill = std::max(1, n - 3);
        auto decode = [&](llama_batch rows) {
            if (llama_decode(ctx.get(), rows) != 0) { throw std::runtime_error("decode failed"); }
            for (int i = 0; i < rows.n_tokens; ++i) {
                const auto * logits = llama_get_logits_ith(ctx.get(), i);
                if (!logits || !std::all_of(logits, logits + n_vocab, [](float x) { return std::isfinite(x); })) {
                    throw std::runtime_error("missing or nonfinite logits");
                }
                if (nll) {
                    const int next = rows.pos[i] + 1;
                    if (next == n) { continue; }
                    const double peak = *std::max_element(logits, logits + n_vocab);
                    double total = 0;
                    for (int j = 0; j < n_vocab; ++j) { total += std::exp(logits[j] - peak); }
                    const double loss = (peak - logits[ids[next]]) + std::log(total);
                    result.write(reinterpret_cast<const char *>(&loss), sizeof(loss));
                } else {
                    result.write(reinterpret_cast<const char *>(logits), n_vocab * sizeof(float));
                }
            }
        };
        try {
            for (int i = 0; i < n;) {
                llama_batch row = batch;
                row.n_tokens = i < prefill ? std::min(chunk, prefill - i) : 1;
                row.token += i;
                row.pos += i;
                row.n_seq_id += i;
                row.seq_id += i;
                row.logits += i;
                decode(row);
                i += row.n_tokens;
            }
        } catch (...) {
            llama_batch_free(batch);
            throw;
        }
        llama_batch_free(batch);
        result.close();
        return result ? 0 : 1;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
