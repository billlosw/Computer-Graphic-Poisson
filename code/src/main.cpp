#include "image/image_io.h"
#include <iostream>
#include <string_view>

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
    if (argc < 6 || argc % 2 != 0) {
        const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
        auto& output = help ? std::cout : std::cerr;
        output << "Usage: poisson_fusion source.jpg target.jpg mask.png out.jpg mode\n"
                  "  0  Seamless cloning\n"
                  "  1  Mixed gradients\n";
        return help ? 0 : 2;
    }
    const std::string mode = argv[5];
    if (mode != "0" && mode != "1") {
        throw std::invalid_argument("Invalid mode");
    }
    cv::setNumThreads(1);
    const fs::path output = argv[4];
    std::vector<fs::path> paths{argv[1],argv[2],argv[3]};
    auto reserve = [&](const fs::path& file) {
        for (const auto& previous : paths) {
            if (fs::weakly_canonical(file) == fs::weakly_canonical(previous) ||
                (fs::exists(file) && fs::exists(previous) && fs::equivalent(file, previous))) {
                throw std::invalid_argument("Cannot overwrite an input file or another output");
            }
        }
        paths.push_back(file);
    };
    reserve(output);
    const auto source = read_rgb(argv[1]);
    const auto target = read_rgb(argv[2]);
    if (source.size() != target.size()) {
        throw std::invalid_argument("Image sizes differ");
    }
    const auto mask = read_mask(argv[3], target.size());
    throw std::logic_error("Solver unavailable");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
