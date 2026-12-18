#include "solver/multigrid.h"
#include <Eigen/Cholesky>
#include <iostream>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static LinearSystem problem(const Domain& domain) {
    cv::Mat1d target(domain.index.size(), 0.);
    auto system = assemble(domain, target, [](cv::Point, cv::Point) { return cv::Vec3d(); });
    system.B.setOnes();
    return system;
}

static Hierarchy inspect(const cv::Mat1b& mask) {
    const auto domain = build_domain(mask);
    auto hierarchy = build_hierarchy(problem(domain).A, domain, {}, 4);
    for (size_t i = 1; i < hierarchy.levels.size(); ++i) {
        const auto& fine = hierarchy.levels[i-1];
        const auto& coarse = hierarchy.levels[i];
        const auto& P = fine.P;
        check(P.rows() > P.cols() && P.cols() == coarse.A.rows(), "Invalid coarsening");
        check((P * Vector::Ones(P.cols())).isApprox(Vector::Ones(P.rows())), "Row sums");
        for (int col = 0; col < P.cols(); ++col) {
            auto point = coarse.pixels[col];
            auto it = std::find(fine.pixels.begin(), fine.pixels.end(), point);
            check(it != fine.pixels.end() && P.coeff(it - fine.pixels.begin(), col) == 1.,
                  "Missing coarse injection");
        }
        const Vector u = Vector::LinSpaced(P.cols(), 1., 2.);
        const Vector lifted = P * u;
        const double energy = lifted.dot(fine.A * lifted);
        check(std::abs(u.dot(coarse.A * u) - energy) < 1e-10 * energy, "Galerkin energy");
        const Eigen::MatrixXd dense(coarse.A);
        check(dense.isApprox(dense.transpose()) && dense.llt().info() == Eigen::Success,
              "Coarse matrix must be SPD");
    }
    return hierarchy;
}

static void test_geometry() {
    cv::Mat1b mask(11,11,uchar(0));
    mask(cv::Rect(0,0,9,9)).setTo(255);
    const auto regular = inspect(mask);
    const auto& P = regular.levels.front().P;
    check(P.cols() == 25 && P.coeff(1,0) == .5 && P.coeff(1,1) == .5, "Edge midpoint");
    for (int col : {0,1,5,6}) check(P.coeff(10,col) == .25, "Cell center");
    Vector x = Vector::Ones(P.rows());
    const Vector b = regular.levels.front().A * x;
    v_cycle(regular, 0, b, x);
    check(x.isOnes(), "Exact solution changed");
    mask(3,4) = mask(4,3) = 0;
    const auto slit = inspect(mask);
    const auto domain = build_domain(mask);
    const auto& points = slit.levels[1].pixels;
    auto corner = std::find(points.begin(), points.end(), cv::Point(4,4));
    check(corner != points.end() &&
          slit.levels[0].P.coeff(domain.index(3,3), corner - points.begin()) == 0,
          "Interpolation crossed a hole");

    mask.setTo(0);
    mask(cv::Rect(2,2,6,6)).setTo(255);
    mask(1,1) = 255;
    const auto blocks = inspect(mask);
    for (size_t i = 1; i < blocks.levels.size(); ++i) {
        const auto& fine = blocks.levels[i-1];
        const auto& coarse = blocks.levels[i];
        for (int row = 0; row < fine.P.rows(); ++row) {
            for (Sparse::InnerIterator entry(fine.P,row); entry; ++entry) {
                check((fine.pixels[row].x == 1) == (coarse.pixels[entry.col()].x == 1),
                      "Disconnected components mixed");
            }
        }
    }
    mask.setTo(0);
    mask.row(3).setTo(255);
    const auto line = inspect(mask);
    check(line.levels.size() == 1 && line.levels.front().stats.promoted == 11 &&
          line.levels.front().stats.stop_reason == "no_reduction", "Thin line disappeared");
    mask.col(4).setTo(255);
    check(inspect(mask).levels.size() > 1, "Cross should coarsen");
}

int main() try {
    test_geometry();
    cv::Mat1b mask(66,66,uchar(0));
    mask(cv::Rect(1,1,64,64)).setTo(255);
    const auto domain = build_domain(mask);
    const auto system = problem(domain);
    Options options;
    options.solver = "mg";
    options.history = true;
    const auto result = solve(system, options, &domain);
    const auto reference = solve(system, {}, nullptr);
    check(result.channels[0].status == "converged", "V-cycle failed");
    check(result.X.isApprox(reference.X, 1e-6), "LDLT mismatch");
    check(result.levels.size() > 1 && result.levels.back().stop_reason == "coarse_limit",
          "Expected a multilevel solve");
    check(result.channels[0].history.size() == result.channels[0].iterations + 1, "History");
    options.max_iter = 1;
    check(solve(system, options, &domain).channels[0].status == "max_iter", "Iteration limit");
    options.levels = 1;
    const auto direct = solve(system, options, &domain);
    check(direct.levels.size() == 1 && direct.levels[0].stop_reason == "level_limit" &&
          direct.X.isApprox(reference.X), "Single-level LDLT");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
