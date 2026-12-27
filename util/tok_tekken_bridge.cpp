#include "tokenizer.hpp"
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    ink::Tokenizer tok;
    tok.load_tekken(argv[1]);
    uint32_t n = 0;
    while (fread(&n, 4, 1, stdin) == 1) {
        if (n == 0) break;
        std::string s(n, '\0');
        if (fread(s.data(), 1, n, stdin) != n) return 3;
        std::vector<int32_t> ids = tok.encode(s, true);
        uint32_t ln = (uint32_t) ids.size();
        fwrite(&ln, 4, 1, stdout);
        if (ln) fwrite(ids.data(), 4, ln, stdout);
        fflush(stdout);
    }
    return 0;
}
