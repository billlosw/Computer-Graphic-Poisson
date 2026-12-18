#include "image/image_io.h"
#include "poisson/reconstruction.h"
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace fs = std::filesystem;

template<class T>
static T parse_number(const std::string& key, const std::string& text) {
    T number{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(number) || number < 0) {
        throw std::invalid_argument("Invalid value for " + key);
    }
    return number;
}

static std::ofstream csv(const fs::path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path);
    stream << std::setprecision(16);
    return stream;
}

static void write_history(const fs::path& path, const SolveResult& solution) {
    auto stream = csv(path);
    stream << "channel,iteration,elapsed_ms,residual,relative\n";
    for (size_t c = 0; c < solution.channels.size(); ++c) {
        const auto& stats = solution.channels[c];
        for (const auto& sample : stats.history) {
            stream << c << ',' << sample.iteration << ',' << sample.ms << ',' << sample.residual << ',';
            if (stats.rhs_norm > 0) stream << sample.residual / stats.rhs_norm;
            stream << '\n';
        }
    }
}

static void metrics(const fs::path& path, const EditResult& result, const Options& options,
                    double total, double decode, double encode, bool success) {
    auto run = csv(path);
    const auto& solution = result.solution;
    const bool single = solution.levels.size() == 1;
    run << "width,height,n,nnz,channels,solver,omega,rtol,atol,max_iter,history,domain_ms,assembly_ms,setup_ms,solve_ms,total_ms,decode_ms,encode_ms,status,levels,smooth,actual_levels,method\n"
        << result.field.cols << ',' << result.field.rows << ',' << result.n << ',' << result.nnz
        << ',' << result.field.channels() << ',' << options.solver << ',';
    if (options.solver == "pcg-ssor") run << options.omega;
    run << ',' << options.rtol << ',' << options.atol << ',' << options.max_iter
        << ',' << options.history << ',' << result.domain_ms
        << ',' << result.assembly_ms << ',' << solution.setup_ms << ',' << solution.solve_ms
        << ',' << total << ',' << decode << ',' << encode << ',' << (success ? "ok" : "failed") << ',';
    if (options.solver == "mg") {
        run << options.levels << ',' << options.smooth << ',' << solution.levels.size() << ',';
        auto levels = csv(path.string()+".levels.csv");
        levels << "level,n,nnz,coarse_count,promoted,stop_reason\n";
        int index = 0;
        for (const auto& level : solution.levels) {
            levels << index++ << ',' << level.n << ',' << level.nnz << ',' << level.coarse_count
                   << ',' << level.promoted << ',' << level.stop_reason << '\n';
        }
    } else {
        run << ",,,";
    }
    if (result.n == 0) run << "empty";
    else run << (single ? "single_level_ldlt" : options.solver);
    run << '\n';
    auto channels = csv(path.string()+".channels.csv");
    channels << "channel,iterations,initial,residual,relative,status\n";
    int index = 0;
    for (const auto& stats : solution.channels) {
        channels << index++ << ',';
        if (options.solver != "ldlt" && !single) channels << stats.iterations;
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
                  "  Operations: flatten, illuminate, tile, recolor, decolor\n"
                  "  Options: --solver ldlt|gs|cg|pcg-ssor|pcg-icc|mg --omega 1.0 (SSOR only)\n"
                  "           --levels 10 --smooth 2 (MG only)\n"
                  "           --rtol 1e-6 --atol 1e-10 --max-iter 10000\n"
                  "           --metrics run.csv --history history.csv --mixed channel|rgb\n";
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
    bool has_omega = false;
    bool has_grid_options = false;
    fs::path stats_path, history_path;
    std::string mixed = "channel";
    for (int i = 6; i < argc; i += 2) {
        const std::string key = argv[i], value = argv[i+1];
        if (!editing && key == "--mixed") mixed = value;
        else if (key == "--solver") options.solver = value;
        else if (key == "--metrics") stats_path = value;
        else if (key == "--history") history_path = value;
        else if (key == "--levels" || key == "--smooth") {
            const int count = parse_number<int>(key, value);
            if (count == 0) throw std::invalid_argument(key + " must be positive");
            if (key == "--levels") options.levels = count;
            else options.smooth = count;
            has_grid_options = true;
        } else if (key == "--omega") {
            options.omega = parse_number<double>(key, value);
            has_omega = true;
        }
        else if (key == "--rtol") options.rtol = parse_number<double>(key, value);
        else if (key == "--atol") options.atol = parse_number<double>(key, value);
        else if (key == "--max-iter") options.max_iter = parse_number<int>(key, value);
        else throw std::invalid_argument("Unknown option: "+key);
    }
    if (options.solver != "ldlt" && options.solver != "gs" && options.solver != "cg" &&
        options.solver != "pcg-ssor" && options.solver != "pcg-icc" && options.solver != "mg") {
        throw std::invalid_argument("Unknown solver: " + options.solver);
    }
    if (has_grid_options && options.solver != "mg") {
        throw std::invalid_argument("--levels and --smooth require mg");
    }
    if (has_omega && (options.solver != "pcg-ssor" || options.omega <= 0 || options.omega >= 2)) {
        throw std::invalid_argument("--omega requires pcg-ssor and a value strictly between 0 and 2");
    }
    if (options.max_iter == 0) throw std::invalid_argument("--max-iter must be positive");
    options.history = !history_path.empty();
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
        if (options.solver == "mg") reserve(stats_path.string()+".levels.csv");
    }
    if (options.history) reserve(history_path);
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
    if (options.history) write_history(history_path, result.solution);
    return success ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
