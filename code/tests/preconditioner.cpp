#include "solver/preconditioner.h"
#include <Eigen/Cholesky>
#include <iostream>
#include <limits>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    Eigen::Matrix2d A;
    A << 4, -1, -1, 4;
    LinearSystem system{A.sparseView(), Eigen::MatrixXd(2,3), Eigen::MatrixXd::Zero(2,3)};
    system.B << 1, 30, 0,
                2, 30, 0;
    system.X0.col(1).setConstant(10);
    const Vector rhs = system.B.col(0);
    const Eigen::Matrix2d D = A.diagonal().asDiagonal();
    const Eigen::Matrix2d L = A.triangularView<Eigen::StrictlyLower>();
    for (double omega : {0.8, 1.0, 1.5}) {
        const Eigen::Matrix2d lower = D + omega * L;
        const Eigen::Matrix2d M = lower * D.diagonal().cwiseInverse().asDiagonal()
                                  * lower.transpose() / (omega * (2 - omega));
        const Vector expected = M.ldlt().solve(rhs);
        const Vector actual = make_ssor(system.A, omega)(rhs);
        check((expected-actual).cwiseAbs().maxCoeff() < 1e-12, "SSOR triangular solves");
        check(rhs.dot(actual) > 0, "SSOR must be positive definite");
    }
    for (double omega : {0., 2., std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        try {
            make_ssor(system.A, omega);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("Accepted an invalid relaxation factor");
    }
    const auto reference = solve(system, {}, nullptr);
    Options options;
    options.rtol = 1e-12;
    for (auto name : {"pcg-ssor", "pcg-icc"}) {
        options.solver = name;
        const auto result = solve(system, options, nullptr);
        check((reference.X - result.X).cwiseAbs().maxCoeff() < 1e-12, "LDLT mismatch");
        check(result.channels[0].status == "converged", "PCG did not converge");
        check(result.channels[1].iterations == 0 && result.channels[2].iterations == 0,
              "Exact and zero initial solutions must exit immediately");
    }
    Vector cg = Vector::Zero(2), identity = cg;
    const auto plain = solve_cg(system.A, rhs, cg, options);
    const auto same = solve_cg(system.A, rhs, identity, options, [](const Vector& r) { return r; });
    check(cg == identity && plain.iterations == same.iterations, "Identity changed CG");
    Vector x = Vector::Zero(2);
    auto invalid = solve_cg(system.A, rhs, x, options, [](const Vector& r) { return -r; });
    check(invalid.status == "nonpositive_preconditioner", "Incorrect breakdown status");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
