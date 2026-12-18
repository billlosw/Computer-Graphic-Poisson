#include "solver/solver.h"
#include <iostream>

static void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

int main() try {
    LinearSystem system{Sparse(2,2), Eigen::MatrixXd::Constant(2,1,30),
                        Eigen::MatrixXd::Zero(2,1)};
    system.A.insert(0,0) = 4;
    system.A.insert(0,1) = -1;
    system.A.insert(1,0) = -1;
    system.A.insert(1,1) = 4;
    system.A.makeCompressed();
    Options options;
    options.history = true;
    options.max_iter = 1;
    options.solver = "gs";
    auto first = solve(system,options,nullptr);
    check(first.X.isApprox(Eigen::Vector2d(7.5,9.375)), "Forward GS sweep");
    Vector backward = Vector::Zero(2);
    sweep(system.A, system.B.col(0), backward, Direction::Backward);
    check(backward.isApprox(Eigen::Vector2d(9.375,7.5)), "Backward GS sweep");
    options.solver = "cg";
    auto cg = solve(system,options,nullptr);
    check(cg.X.isConstant(10) && cg.channels[0].iterations == 1, "One-step CG");

    for (auto name : {"gs","cg"}) {
        options.solver = name;
        system.B << 1,2;
        system.X0.setZero();
        auto stopped = solve(system,options,nullptr);
        const auto& stats = stopped.channels[0];
        check(stats.status == "max_iter" && stats.history.size() == 2, "Iteration limit");
        check(stats.history.back().residual == (system.B-system.A*stopped.X).norm(),
              "Last sample must use the true residual");
        Options fast = options;
        fast.history = false;
        fast.max_iter = 100;
        auto converged = solve(system,fast,nullptr);
        const auto& channel = converged.channels.front();
        check(channel.status == "converged" && channel.history.empty(), "Timing run");
        check((system.B-system.A*converged.X).norm() <= fast.rtol * system.B.norm(),
              "True residual without history");
        system.B.setConstant(30);
        system.X0.setConstant(10);
        auto exact = solve(system,options,nullptr);
        check(exact.channels[0].iterations == 0 && exact.channels[0].status == "converged",
              "Exact initial guess");
        system.B.setZero();
        options.max_iter = 100;
        auto zero = solve(system,options,nullptr);
        check(zero.channels[0].residual <= options.atol, "Zero RHS");
        options.max_iter = 1;
    }
    system.A *= -1;
    system.X0.setZero();
    system.B.setOnes();
    check(solve(system,options,nullptr).channels[0].status == "nonpositive_curvature",
          "Indefinite operator");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
