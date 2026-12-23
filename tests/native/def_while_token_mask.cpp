// Model-free token-piece mask checks against pinned upstream llama.cpp.
// Synthetic token IDs/pieces and fake rankings, no vocab/model/server.
#include "llama-grammar.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Grammar = std::unique_ptr<llama_grammar, decltype(&llama_grammar_free_impl)>;
static unsigned checks = 0;
static void check(bool ok, const char *label) {
    ++checks;
    if (!ok) throw std::runtime_error(label);
}

static Grammar fresh(const std::string &text) {
    Grammar g(llama_grammar_init_impl(nullptr, text.c_str(), "root", false,
                                     nullptr, 0, nullptr, 0), llama_grammar_free_impl);
    if (!g) throw std::runtime_error("native grammar init failed");
    return g;
}

static bool complete(llama_grammar &g) {
    const auto &stacks = llama_grammar_get_stacks(&g);
    return std::any_of(stacks.begin(), stacks.end(), [](const auto &s){ return s.empty(); });
}

// Same native rejection primitive as upstream test-grammar-integration.cpp.
// In the actual backend apply_impl obtains token pieces from a model vocab.
// Here pieces are explicitly synthetic and no real vocabulary is initialized.
static bool mask_allows(llama_grammar &g, llama_token id, const std::string &piece) {
    if (piece.empty() || piece.front() == '\0') return false;
    const auto decoded = llama_grammar_decode_utf8(piece, g.partial_utf8);
    llama_grammar_candidates rejects = {{0, decoded.first.data(), decoded.second, id,
                                          llama_grammar_is_opaque(g, id)}};
    for (const auto &stack : llama_grammar_get_stacks(&g)) {
        rejects = llama_grammar_reject_candidates_for_stack(
            llama_grammar_get_rules(&g), stack, rejects);
    }
    return rejects.empty();
}

static bool accepts_on_clone(llama_grammar &g, llama_token id, const std::string &piece) {
    Grammar copy(llama_grammar_clone_impl(g), llama_grammar_free_impl);
    if (!copy) throw std::runtime_error("native clone failed");
    try {
        llama_grammar_accept_token(*copy, id, piece);
        return true;
    } catch (const std::runtime_error &) {
        return false;
    }
}

struct Step { std::string good; std::vector<std::string> bad; };

int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: token-mask <grammar>");
        std::ifstream in(argv[1], std::ios::binary);
        if (!in) throw std::runtime_error("grammar unreadable");
        const std::string grammar((std::istreambuf_iterator<char>(in)), {});
        auto g = fresh(grammar);
        const std::vector<Step> steps = {
            {"@U", {"```uvi\n", "Voici ", "DEF ", "@X"}},
            {"VI\nDEF ", {"VI\n```", "VI\n ", "X"}},
            {"JetonPublic(x) -", {"JetonPublic(x):\n", "JetonPublic(x)\n", "JetonPublic(x) -> x"}},
            {">\n    a = 0\n    %% x > 0 -", {":\n", "> a = 0\n", ">\na = 0\n"}},
            {">\n        a = a + 1\n", {"> a = a + 1", ">\n    a = a + 1", ">\n\t"}},
            {"        x = x - 1\n", {"        x = x - 1 |", "            x = x - 1\n"}},
            {"    _retour = a\nCALL ", {"_retour = a", "    _retour = a |", "    _retour = a\n```"}},
            {"JetonPublic(3) -> r\n! r\n", {"JetonPublic(3):", "JetonPublic(3) -> r\nVoici", "JetonPublic(3) -> r\n!```"}}
        };
        std::string emitted;
        llama_token id = 100;
        for (const auto &step : steps) {
            // EOS condition in apply_impl is the presence of a completed stack.
            check(!complete(*g), "EOS incorrectly available for incomplete prefix");
            check(!mask_allows(*g, id++, ""), "empty candidate must be forbidden");
            // Invalid decoys would outrank the good piece in a fake unmasked
            // candidate list; make sure the native mask rejects all of them.
            for (const auto &bad : step.bad) {
                llama_token t = id++;
                check(!mask_allows(*g, t, bad), "invalid high-ranked token survived");
                check(!accepts_on_clone(*g, t, bad), "native accept disagrees with rejection");
            }
            llama_token good = id++;
            check(mask_allows(*g, good, step.good), "valid piece masked");
            check(accepts_on_clone(*g, good, step.good), "native accept disagrees with mask");
            llama_grammar_accept_token(*g, good, step.good);
            emitted += step.good;
        }
        check(complete(*g), "EOS unavailable at completed script");
        check(!mask_allows(*g, id++, "```"), "trailing fence survived");
        check(!mask_allows(*g, id++, "Explication"), "trailing prose survived");
        // Different token boundaries must accept precisely the same public
        // text without rewriting it, including splitting the two arrows.
        auto chars = fresh(grammar);
        for (char c : emitted) {
            std::string piece(1, c);
            check(mask_allows(*chars, id, piece), "single-byte valid piece masked");
            llama_grammar_accept_token(*chars, id++, piece);
        }
        check(complete(*chars), "different segmentation did not complete");
        // Fresh request starts from root, not the last request's grammar state.
        auto reset = fresh(grammar);
        check(!complete(*reset), "fresh grammar retained old completion");
        check(mask_allows(*reset, id++, "@UVI\n"), "fresh grammar cannot start");
        check(!mask_allows(*reset, id++, "! r\n"), "fresh grammar accepts suffix");
        // A structural constraint is not semantic proof: a well-formed
        // different arithmetic constant remains legal under the mask.
        std::string wrong = emitted;
        auto at = wrong.find("a = a + 1");
        check(at != std::string::npos, "synthetic arithmetic fixture missing");
        wrong.replace(at, std::string("a = a + 1").size(), "a = a + 9");
        auto semantics = fresh(grammar);
        check(mask_allows(*semantics, id, wrong), "unexpected semantic restriction");
        llama_grammar_accept_token(*semantics, id++, wrong);
        check(complete(*semantics), "syntax-valid wrong code not accepted");
        std::cout << checks << "/" << checks << " native token-piece checks passed; no model, no real vocab.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "token mask fixture failed: " << e.what() << "\n";
        return 1;
    }
}
