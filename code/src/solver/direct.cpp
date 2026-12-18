#include "preconditioner.h"
#include "multigrid.h"
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCholesky>

static SolveResult solve_direct(const LinearSystem& system) {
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

bool ChannelResult::stop(int step, double norm, const Options& options, Clock::time_point start) {
    iterations = step;
    residual = norm;
    if (step == 0) initial = norm;
    if (options.history) history.push_back({step, elapsed_ms(start), norm});
    if (!std::isfinite(norm) || !std::isfinite(rhs_norm)) status = "nonfinite";
    else if (norm <= tolerance(options)) status = "converged";
    else if (step >= options.max_iter) status = "max_iter";
    else return false;
    return true;
}

SolveResult solve(const LinearSystem& system, const Options& options, const Domain* geometry) {
    if (options.solver == "ldlt") return solve_direct(system);
    if (options.solver == "mg") {
        if (!geometry) throw std::invalid_argument("Multigrid requires pixel coordinates");
        return solve_multigrid(system, options, *geometry);
    }
    SolveResult result;
    ApplyInverse apply_inverse;
    Eigen::IncompleteCholesky<double> icc;
    const auto setup = Clock::now();
    if (options.solver == "pcg-ssor") {
        apply_inverse = make_ssor(system.A, options.omega);
    } else if (options.solver == "pcg-icc") {
        icc.compute(system.A);
        if (icc.info() != Eigen::Success) {
            throw std::runtime_error("Incomplete Cholesky factorization failed");
        }
        apply_inverse = [&icc](const Vector& residual) -> Vector {
            return icc.solve(residual);
        };
    } else if (options.solver != "gs" && options.solver != "cg") {
        throw std::invalid_argument("Unknown solver");
    }
    if (apply_inverse) result.setup_ms = elapsed_ms(setup);
    const auto start = Clock::now();
    result.X.resizeLike(system.X0);
    for (int c = 0; c < system.B.cols(); ++c) {
        Vector x = system.X0.col(c);
        const Vector b = system.B.col(c);
        auto stats = options.solver == "gs" ? solve_gs(system.A, b, x, options)
                                            : solve_cg(system.A, b, x, options, apply_inverse);
        result.X.col(c) = x;
        result.channels.push_back(std::move(stats));
    }
    result.solve_ms = elapsed_ms(start);
    return result;
}
