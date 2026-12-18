#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    auto& output = help ? std::cout : std::cerr;
    output << "Usage: poisson_fusion source.jpg target.jpg mask.png out.jpg mode\n"
              "  0  Seamless cloning\n"
              "  1  Mixed gradients\n";
    return help ? 0 : 2;
}
