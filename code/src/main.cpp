#include "image/image_io.h"
#include "poisson/reconstruction.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace fs = std::filesystem;

static std::ofstream csv(const fs::path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path);
    stream << std::setprecision(16);
    return stream;
}

static void metrics(const fs::path& path, const EditResult& result, const Options& options,
                    double total, double decode, double encode, bool success) {
    auto run = csv(path);
    const auto& solution = result.solution;
    run << "width,height,n,nnz,channels,solver,domain_ms,assembly_ms,setup_ms,solve_ms,total_ms,decode_ms,encode_ms,status\n"
        << result.field.cols << ',' << result.field.rows << ',' << result.n << ',' << result.nnz
        << ',' << result.field.channels() << ',' << options.solver << ',' << result.domain_ms
        << ',' << result.assembly_ms << ',' << solution.setup_ms << ',' << solution.solve_ms
        << ',' << total << ',' << decode << ',' << encode << ',' << (success ? "ok" : "failed") << '\n';
    auto channels = csv(path.string()+".channels.csv");
    channels << "channel,iterations,initial,residual,relative,status\n";
    int index = 0;
    for (const auto& stats : solution.channels) {
        channels << index++ << ',';
        if (options.solver != "ldlt") channels << stats.iterations;
        channels << ',' << stats.initial << ',' << stats.residual << ',';
        if (stats.rhs_norm > 0) channels << stats.residual/stats.rhs_norm;
        channels << ',' << stats.status << '\n';
    }
}

int main(int argc, char** argv) try {
    if (argc < 6 || argc % 2 != 0) {
        const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
        auto& output = help ? std::cout : std::cerr;
        output << "Usage: poisson_fusion source.jpg target.jpg mask.png out.jpg mode\n"
                  "  0  Seamless cloning\n"
                  "  1  Mixed gradients\n"
                  "       poisson_fusion edit operation bg.png mask.png out.png\n"
                  "  Operations: flatten, illuminate, tile, recolor, decolor\n";
        return help ? 0 : 2;
    }
    const bool editing = std::string_view(argv[1]) == "edit" && is_edit_operation(argv[2]);
    const std::string operation = editing ? argv[2] : "";
    const std::string mode = editing ? "" : argv[5];
    if (!editing && mode != "0" && mode != "1") {
        throw std::invalid_argument("Invalid mode");
    }
    cv::setNumThreads(1);
    Options options;
    fs::path stats_path;
    std::string mixed = "channel";
    for (int i = 6; i < argc; i += 2) {
        const std::string key = argv[i], value = argv[i+1];
        if (!editing && key == "--mixed") mixed = value;
        else if (key == "--solver") options.solver = value;
        else if (key == "--metrics") stats_path = value;
        else throw std::invalid_argument("Unknown option: "+key);
    }
    const fs::path output = argv[editing ? 5 : 4];
    const fs::path target_path = argv[editing ? 3 : 2];
    const fs::path mask_path = argv[editing ? 4 : 3];
    std::vector<fs::path> paths{target_path, mask_path};
    if (!editing) paths.emplace_back(argv[1]);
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
    if (!stats_path.empty()) {
        reserve(stats_path);
        reserve(stats_path.string()+".channels.csv");
    }
    auto start = Clock::now();
    const auto source = editing ? cv::Mat() : read_rgb(argv[1]);
    const auto target = read_rgb(target_path);
    if (!editing && source.size() != target.size()) {
        throw std::invalid_argument("Image sizes differ");
    }
    const auto mask = read_mask(mask_path, target.size());
    const double decode = elapsed_ms(start);
    start = Clock::now();
    auto problem = editing ? make_edit(operation, target, mask)
                           : make_clone(source, target, std::stoi(mode), mixed);
    auto result = reconstruct(problem,mask,options);
    const auto rgb = restore_rgb(operation, target, result.field, mask);
    const double total = elapsed_ms(start);
    bool success = true;
    for (const auto& stats : result.solution.channels) {
        if (stats.status != "converged") {
            std::cerr << stats.status << '\n';
            success = false;
        }
    }
    start = Clock::now();
    if (success) write_rgb(output,rgb);
    const double encode = elapsed_ms(start);
    if (!stats_path.empty()) metrics(stats_path,result,options,total,decode,encode,success);
    return success ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
