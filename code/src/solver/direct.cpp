#include "solver.h"
#include <Eigen/SparseCholesky>

SolveResult solve(const LinearSystem& system, const Options& options, const Domain*) {
    if (options.solver != "ldlt") throw std::invalid_argument("Unknown solver");
    SolveResult result;
    auto start = Clock::now();
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> factor;
    factor.compute(system.A);
    if (factor.info() != Eigen::Success || factor.vectorD().minCoeff() <= 0) {
        throw std::runtime_error("LDLT factorization failed");
    }
    result.setup_ms = elapsed_ms(start);
    start = Clock::now();
    result.X = factor.solve(system.B);
    result.solve_ms = elapsed_ms(start);
    if (!result.X.allFinite()) throw std::runtime_error("Invalid LDLT solution");
    for (int c = 0; c < system.B.cols(); ++c) {
        ChannelResult stats;
        auto b = system.B.col(c);
        stats.rhs_norm = b.norm();
        stats.initial = (b-system.A*system.X0.col(c)).norm();
        stats.residual = (b-system.A*result.X.col(c)).norm();
        result.channels.push_back(stats);
    }
    return result;
}
