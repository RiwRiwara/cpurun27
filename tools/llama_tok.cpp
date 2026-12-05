// Tokenize text with the GGUF's own tokenizer (llama.cpp, vocab only) and print the ids, comma-separated.
// Usage: llama_tok <model.gguf> "<text>"   (special tokens like <|im_start|> are parsed)
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf text\n", argv[0]); return 1; }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> t(8192);
    int n = llama_tokenize(vocab, argv[2], strlen(argv[2]), t.data(), t.size(), false, true);
    for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", t[i]);
    printf("\n");
    llama_model_free(model);
    return 0;
}
