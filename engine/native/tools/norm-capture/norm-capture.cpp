// H5 norm heal — capture step (KS, 2026-12-21). Design: Research_Papers/H5_NORM_HEAL_DESIGN_2026-12-21.md
// Pairs every normalized tensor before its gain ("norm-<il>" / "norm") with the gained output that follows
// ("attn_norm-<il>", "ffn_norm-<il>", ..., "result_norm"). Keys are "<post>#<occurrence>" so looped models get one key per pass.
//   --nc-mode ref   : write the reference model's post-gain activations to <dir>/<key>.f32
//   --nc-mode quant : read them back and accumulate per channel sum(n_q*y_ref) and sum(n_q^2) into <dir>/<key>.sums (f64 [2][C])
// Run both modes on the same text (-f) and the same token count (-c = -b = -ub = T). One decode call, so occurrences line up.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <clocale>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct nc_state {
    bool ref = true;
    std::string dir;
    std::vector<float> buf;
    std::map<const ggml_tensor *, std::vector<float>> pre;   // normalized tensors seen this graph, by node
    std::map<std::string, int> occ;
    int pairs = 0;
};

static bool is_pre(const char * n)  { return strcmp(n, "norm") == 0 || strncmp(n, "norm-", 5) == 0; }
// Any gain multiply: a MUL whose inputs are a captured normalized tensor and an F32 1-D weight (the real GGUF gain tensor).
static const ggml_tensor * gain_of(const ggml_tensor * t, const nc_state * s, const ggml_tensor ** pre) {
    if (t->op != GGML_OP_MUL) return nullptr;
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * a = t->src[i], * w = t->src[1 - i];
        if (a && w && s->pre.count(a) && w->type == GGML_TYPE_F32 && ggml_n_dims(w) == 1 && w->name[0] != '\0') { *pre = a; return w; }
    }
    return nullptr;
}

static bool nc_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * s = (nc_state *) ud;
    const char * n = t->name;
    const ggml_tensor * pre_t = nullptr;
    const ggml_tensor * w = gain_of(t, s, &pre_t);
    const bool want = t->type == GGML_TYPE_F32 && (is_pre(n) || w != nullptr);
    if (ask) return want;   // the normalized input was captured in an earlier split, so gain_of already sees it
    if (!want) return true;
    const size_t ne = ggml_nelements(t);
    s->buf.resize(ne);
    ggml_backend_tensor_get(t, s->buf.data(), 0, ne * sizeof(float));
    if (is_pre(n) && !w) { s->pre[t] = s->buf; return true; }
    if (!w) return true;
    const std::vector<float> & pre = s->pre.at(pre_t);
    if (pre.size() != ne) return true;                                        // broadcast shapes only
    const std::string key = std::string(w->name) + "#" + std::to_string(s->occ[w->name]++);   // exact GGUF tensor name
    const int64_t C = t->ne[0], T = (int64_t) (ne / C);
    if (s->ref) {
        std::ofstream f(s->dir + "/" + key + ".f32", std::ios::binary);
        f.write((const char *) s->buf.data(), ne * sizeof(float));
    } else {
        std::ifstream f(s->dir + "/" + key + ".f32", std::ios::binary);
        std::vector<float> y(ne);
        if (!f.read((char *) y.data(), ne * sizeof(float))) { LOG_ERR("missing reference capture %s\n", key.c_str()); return true; }
        std::vector<double> acc(2 * C, 0.0);
        for (int64_t tk = 0; tk < T; ++tk)
            for (int64_t c = 0; c < C; ++c) {
                const double q = pre[tk * C + c];
                acc[c] += q * y[tk * C + c];
                acc[C + c] += q * q;
            }
        std::ofstream o(s->dir + "/" + key + ".sums", std::ios::binary);
        o.write((const char *) acc.data(), acc.size() * sizeof(double));
    }
    s->pairs++;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    nc_state st;
    std::vector<char *> args;   // strip our two options, pass the rest to the common parser
    for (int i = 0; i < argc; ++i) {
        if (i + 1 < argc && strcmp(argv[i], "--nc-mode") == 0) { st.ref = strcmp(argv[++i], "ref") == 0; continue; }
        if (i + 1 < argc && strcmp(argv[i], "--nc-dir") == 0)  { st.dir = argv[++i]; continue; }
        args.push_back(argv[i]);
    }
    if (st.dir.empty()) { fprintf(stderr, "usage: llama-norm-capture --nc-mode ref|quant --nc-dir DIR -m MODEL -f TEXT -c T -b T -ub T [-ngl N]\n"); return 1; }
    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = nc_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) { LOG_ERR("failed to init\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::vector<llama_token> tok = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    const size_t T = (size_t) params.n_ctx;
    if (tok.size() > T) tok.resize(T);
    LOG_INF("norm-capture: %s mode, %zu tokens\n", st.ref ? "ref" : "quant", tok.size());
    common_batch batch = common_batch_get_one(ctx, tok);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("decode failed\n"); return 1; }
    fprintf(stdout, "NORM_CAPTURE_DONE pairs=%d tokens=%zu mode=%s\n", st.pairs, tok.size(), st.ref ? "ref" : "quant");
    llama_backend_free();
    return 0;
}
