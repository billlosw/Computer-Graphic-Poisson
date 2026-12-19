#include "poisson/reconstruction.h"
#include "image/image_io.h"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <map>

static bool compare(const std::string& name, const Domain& domain, const LinearSystem& system,
                    const Options& options, const Eigen::MatrixXd& expected, double reference_ms,
                    bool known) {
    const auto result = solve(system, options, &domain);
    bool passed = true;
    for (int c = 0; c < system.B.cols(); ++c) {
        const auto& stats = result.channels[c];
        const Vector difference = result.X.col(c) - expected.col(c);
        const double norm = expected.col(c).norm();
        const double residual = (system.B.col(c) - system.A * result.X.col(c)).norm();
        const double tolerance = std::max(options.atol, options.rtol * system.B.col(c).norm());
        const bool accurate = norm == 0 ? difference.norm() < 1e-7 : difference.norm()/norm < 1e-7;
        passed &= stats.status == "converged" && residual <= tolerance && (!known || accurate);
        std::cout << name << ',' << options.solver << ',' << domain.pixels.size() << ',' << c
                  << ',' << options.rtol << ',' << residual << ',' << tolerance << ',';
        if (norm > 0) std::cout << difference.norm()/norm;
        std::cout << ',' << difference.norm() << ',' << difference.cwiseAbs().maxCoeff()
                  << ',' << reference_ms << ',' << stats.status << '\n';
    }
    return passed;
}

static bool known_solutions() {
    Options options;
    options.rtol = 1e-10;
    bool passed = true;
    for (std::string shape : {"square", "hole", "blocks", "edge", "strip"}) {
        cv::Mat1b mask(24,24,uchar(0));
        mask(cv::Rect(2,2,20,20)).setTo(255);
        if (shape == "hole") mask(cv::Rect(8,8,8,8)).setTo(0);
        if (shape == "blocks") mask.col(12).setTo(0);
        if (shape == "edge") mask(cv::Rect(0,2,2,20)).setTo(255);
        if (shape == "strip") mask(cv::Rect(3,2,19,20)).setTo(0);
        const auto domain = build_domain(mask);
        const cv::Mat target(mask.size(), CV_64FC3, cv::Scalar::all(1));
        auto system = assemble(domain, target, [](cv::Point, cv::Point) { return cv::Vec3d(); });
        Eigen::MatrixXd exact(system.A.rows(),3);
        for (int i = 0; i < system.A.rows(); ++i) {
            const auto p = domain.pixels[i];
            exact.row(i) << p.x + 2*p.y, p.x*p.y - 50, 0;
        }
        system.B = system.A * exact;
        for (auto solver : {"ldlt", "gs", "cg", "pcg-ssor", "pcg-icc", "mg"}) {
            options.solver = solver;
            passed &= compare(shape, domain, system, options, exact, 0., true);
            if (shape == "square") {
                const cv::Mat1b empty(mask.size(), uchar(0));
                const auto result = reconstruct(make_clone(target,target,0,"channel"), empty, options);
                if (result.n || !result.solution.channels.empty() || cv::norm(result.field,target) != 0)
                    throw std::runtime_error("Empty mask changed the target");
            }
        }
    }
    return passed;
}

static bool real_case(const std::string& name, const Options& options) {
    const std::map<std::string,std::string> folders = {
        {"01","01_seamless_cloning"}, {"02","02_mixed_gradients"}, {"03","03_texture_flattening"},
        {"04","04_illumination"}, {"05","05_seamless_tiling"}, {"06","06_color_editing"},
        {"07","07_concealment"}, {"08","08_feature_exchange"}
    };
    const std::map<std::string,std::string> edits = {
        {"03","flatten"}, {"04","illuminate"}, {"05","tile"}, {"06","decolor"}
    };
    if (!folders.count(name)) throw std::invalid_argument("Expected case 01 through 08");
    const auto folder = std::filesystem::path(SAMPLE_ROOT) / folders.at(name);
    const auto target = read_rgb(folder / "bg.png");
    const auto mask = read_mask(folder / "mask.png", target.size());
    const auto problem = edits.count(name) ? make_edit(edits.at(name), target, mask)
        : make_clone(read_rgb(folder / "fg.png"), target, name == "02", "channel");
    const auto domain = build_domain(problem.solve_mask(mask), problem.boundary);
    const auto system = assemble(domain, problem.target, problem.guidance);
    const auto reference = solve(system, {}, &domain);
    return compare(name, domain, system, options, reference.X,
                   reference.setup_ms + reference.solve_ms, false);
}

int main(int argc, char** argv) try {
    cv::setNumThreads(1);
    std::cout << std::setprecision(17)
              << "case,solver,n,channel,rtol,residual,tolerance,relative_error,absolute_error,max_error,reference_ms,status\n";
    if (argc == 1) return known_solutions() ? 0 : 1;
    if (argc % 2 == 0) throw std::invalid_argument("Missing option value");
    Options options;
    std::string name;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i], value = argv[i+1];
        if (key == "--case") name = value;
        else if (key == "--solver") options.solver = value;
        else if (key == "--rtol") {
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, options.rtol);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                !std::isfinite(options.rtol) || options.rtol < 0)
                throw std::invalid_argument("Invalid rtol");
        } else throw std::invalid_argument("Unknown option: " + key);
    }
    return real_case(name, options) ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
