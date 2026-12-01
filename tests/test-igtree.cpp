// Tests the IGTree reader (common/igtree.h) on a four-node tree written with the gguf API.

#include "igtree.h"

#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static void add_i32(struct ggml_context * ctx, struct gguf_context * gctx, const char * name, const std::vector<int32_t> & values) {
    struct ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) values.size());
    ggml_set_name(t, name);
    memcpy(t->data, values.data(), values.size() * sizeof(int32_t));
    gguf_add_tensor(gctx, t);
}

// window of 2 tokens; the tree looks at the last token first, then at the one before it
//
//   root            -> 10  (6 of 10)
//     last = 5      -> 11  (3 of 4)
//       before = 7  -> 12  (1 of 1)
//     last = 6      -> 13  (2 of 2)
//
// `broken` writes a damaged tree, which the reader must refuse:
//   1: a child offset beyond the last node
//   2: a predicted token outside the vocabulary
//   3: children that are not sorted by token
static std::string write_tree(bool with_counts, int broken = 0) {
    struct ggml_init_params ip = { 1024 * 1024, nullptr, false };
    struct ggml_context * ctx  = ggml_init(ip);
    struct gguf_context * gctx = gguf_init_empty();

    const int32_t order[2] = { 1, 0 };

    gguf_set_val_str (gctx, "general.architecture", "olifant-igtree");
    gguf_set_val_str (gctx, "general.name",         "test");
    gguf_set_val_u32 (gctx, "igtree.window_size",   2);
    gguf_set_arr_data(gctx, "igtree.feature_order", GGUF_TYPE_INT32, order, 2);
    gguf_set_val_i32 (gctx, "igtree.pad_token_id",  99);
    gguf_set_val_bool(gctx, "igtree.has_counts",    with_counts);
    gguf_set_val_u64 (gctx, "igtree.node_count",    4);
    gguf_set_val_u32 (gctx, "igtree.vocab_size",    100);
    gguf_set_val_u64 (gctx, "igtree.vocab_hash",    42);

    add_i32(ctx, gctx, "igtree.edge_token",    { -1, broken == 3 ? 6 : 5, broken == 3 ? 5 : 6, 7 });
    add_i32(ctx, gctx, "igtree.default_token", { 10, 11, 13, broken == 2 ? 100 : 12 });
    add_i32(ctx, gctx, "igtree.child_offset",  { 1, 3, broken == 1 ? 400 : 4, 4, 4 });
    if (with_counts) {
        add_i32(ctx, gctx, "igtree.default_count", { 6, 3, 2, 1 });
        add_i32(ctx, gctx, "igtree.total_count",   { 10, 4, 2, 1 });
    }

    const char * tmp = getenv("TMPDIR");
    const std::string path = std::string(tmp ? tmp : "/tmp") + (with_counts ? "/test-igtree-counts.gguf" : "/test-igtree.gguf");
    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    assert(ok);

    gguf_free(gctx);
    ggml_free(ctx);
    return path;
}

int main() {
    std::string err;

    {
        common_igtree tree;
        assert(!tree.load("/nonexistent/igtree.gguf", err));
        assert(!err.empty());
    }

    {
        const std::string path = write_tree(true);
        common_igtree tree;
        if (!tree.load(path, err)) {
            fprintf(stderr, "load failed: %s\n", err.c_str());
            return 1;
        }
        assert(tree.window_size() == 2);
        assert(tree.node_count() == 4);
        assert(tree.pad_token() == 99);
        assert(tree.vocab_size() == 100);
        assert(tree.vocab_hash() == 42);
        assert(tree.has_counts());

        const int32_t both[2]   = { 7, 5 };   // both tokens match
        const int32_t last[2]   = { 9, 5 };   // only the last token matches
        const int32_t leaf[2]   = { 7, 6 };   // the node for 6 has no children
        const int32_t none[2]   = { 5, 9 };   // nothing matches: the root's default

        auto p = tree.predict(both);
        assert(p.token == 12 && p.depth == 2 && p.count == 1 && p.total == 1);
        p = tree.predict(last);
        assert(p.token == 11 && p.depth == 1 && p.count == 3 && p.total == 4);
        assert(p.prob() == 0.75);
        p = tree.predict(leaf);
        assert(p.token == 13 && p.depth == 1 && p.count == 2 && p.total == 2);
        p = tree.predict(none);
        assert(p.token == 10 && p.depth == 0 && p.count == 6 && p.total == 10);

        remove(path.c_str());
    }

    {
        const std::string path = write_tree(false);
        common_igtree tree;
        assert(tree.load(path, err));
        assert(!tree.has_counts());

        const int32_t both[2] = { 7, 5 };
        const auto p = tree.predict(both);
        assert(p.token == 12 && p.depth == 2 && p.count == 0 && p.total == 0 && p.prob() == 0.0);

        remove(path.c_str());
    }

    for (int broken = 1; broken <= 3; broken++) {
        const std::string path = write_tree(true, broken);
        common_igtree tree;
        err.clear();
        assert(!tree.load(path, err));
        assert(!err.empty());
        remove(path.c_str());
    }

    {
        // the vocabulary hash depends on the order and on the token boundaries
        uint64_t a = common_igtree::vocab_hash_init();
        a = common_igtree::vocab_hash_add(a, "ab");
        a = common_igtree::vocab_hash_add(a, "c");
        uint64_t b = common_igtree::vocab_hash_init();
        b = common_igtree::vocab_hash_add(b, "a");
        b = common_igtree::vocab_hash_add(b, "bc");
        uint64_t c = common_igtree::vocab_hash_init();
        c = common_igtree::vocab_hash_add(c, "c");
        c = common_igtree::vocab_hash_add(c, "ab");
        assert(a != b && a != c && b != c);
    }

    printf("test-igtree: OK\n");
    return 0;
}
