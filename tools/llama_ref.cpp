// Reference logits from llama.cpp (PrismML fork) for cpurun27's GGUF models.
// Writes the same RIWEVAL1 format as scripts/eval_qwen.py: per document the token ids, then per
// position logsumexp + top-64 (id, logit). Also prints a greedy continuation for a quick text check.
//
// Build (see bench/mac_27b.sh): clang++ -std=c++17 -O2 tools/llama_ref.cpp -I<llama>/include
//   -I<llama>/ggml/include -L<llama>/build/bin -lllama -lggml -lggml-base -Wl,-rpath,<llama>/build/bin
// Usage: llama_ref <model.gguf> <out.eval.bin> [n_gpu_layers=0] [threads=4]

#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// The six documents are shared with scripts/eval_qwen.py: eval/data/eval_docs.txt, separated by a
// "----8<----" line (CPURUN_EVAL_TEXT overrides the path; run from the repository root).
static std::vector<std::string> load_docs() {
    const char * path = getenv("CPURUN_EVAL_TEXT") ? getenv("CPURUN_EVAL_TEXT") : "eval/data/eval_docs.txt";
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    std::string s;
    char buf[65536];
    size_t r;
    while ((r = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, r);
    fclose(f);
    std::vector<std::string> docs;
    const std::string sep = "\n----8<----\n";
    size_t start = 0, at;
    while ((at = s.find(sep, start)) != std::string::npos) { docs.push_back(s.substr(start, at - start)); start = at + sep.size(); }
    docs.push_back(s.substr(start));
    return docs;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf out.eval.bin [n_gpu_layers] [threads]\n", argv[0]);
        return 1;
    }
    const int ngl = argc > 3 ? atoi(argv[3]) : 0;
    const int nth = argc > 4 ? atoi(argv[4]) : 4;
    const int K = 64;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    FILE * f = fopen(argv[2], "wb");
    const std::vector<std::string> DOCS = load_docs();
    const int n_docs = (int) DOCS.size();
    fwrite("RIWEVAL1", 1, 8, f);
    uint32_t hdr[2] = { (uint32_t) n_docs, (uint32_t) K };
    fwrite(hdr, 4, 2, f);
    int total = 0;
    for (int d = 0; d < n_docs; d++) {
        std::vector<llama_token> toks(4096);
        int n = llama_tokenize(vocab, DOCS[d].c_str(), DOCS[d].size(), toks.data(), toks.size(), false, true);
        if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        toks.resize(n);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) {
            b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        uint32_t un = n;
        fwrite(&un, 4, 1, f);
        for (int i = 0; i < n; i++) { uint32_t t = toks[i]; fwrite(&t, 4, 1, f); }
        std::vector<int> idx(n_vocab);
        for (int i = 0; i < n; i++) {
            const float * lg = llama_get_logits_ith(ctx, i);
            double m = -1e30; for (int v = 0; v < n_vocab; v++) m = std::max(m, (double) lg[v]);
            double s = 0; for (int v = 0; v < n_vocab; v++) s += std::exp(lg[v] - m);
            float lse = (float) (m + std::log(s));
            for (int v = 0; v < n_vocab; v++) idx[v] = v;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int c) { return lg[a] > lg[c]; });
            fwrite(&lse, 4, 1, f);
            for (int k = 0; k < K; k++) { uint32_t t = idx[k]; fwrite(&t, 4, 1, f); }
            for (int k = 0; k < K; k++) { float v = lg[idx[k]]; fwrite(&v, 4, 1, f); }
        }
        llama_batch_free(b);
        total += n;
        fprintf(stderr, "doc %d: %d tokens\n", d, n);
    }
    fclose(f);
    fprintf(stderr, "saved %s: %d docs, %d positions, top-%d\n", argv[2], n_docs, total, K);

    // greedy continuation of a short chat prompt, for a text-level check
    const char * prompt = "<|im_start|>user\nWhat is the capital of Thailand? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<llama_token> pt(256);
    int np = llama_tokenize(vocab, prompt, strlen(prompt), pt.data(), pt.size(), false, true);
    pt.resize(np);
    printf("prompt ids:");
    for (int i = 0; i < np; i++) printf("%s%d", i ? "," : " ", pt[i]);
    printf("\n");
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch b = llama_batch_init(np, 0, 1);
    for (int i = 0; i < np; i++) { b.token[i] = pt[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == np - 1; }
    b.n_tokens = np;
    llama_decode(ctx, b);
    llama_batch_free(b);
    printf("greedy ids:");
    int pos = np;
    for (int s = 0; s < 24; s++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        int best = 0; for (int v = 1; v < n_vocab; v++) if (lg[v] > lg[best]) best = v;
        printf(" %d", best);
        llama_batch one = llama_batch_init(1, 0, 1);
        one.token[0] = best; one.pos[0] = pos++; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1; one.n_tokens = 1;
        llama_decode(ctx, one);
        llama_batch_free(one);
    }
    printf("\n");
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
