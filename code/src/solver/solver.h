#pragma once
#include "poisson/assembly.h"
#include <chrono>

using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

struct Options {
    std::string solver = "ldlt";
    double rtol = 1e-6;
    double atol = 1e-10;
    int max_iter = 10000;
    double omega = 1;
    int levels = 10;
    int smooth = 2;
    bool history = false;
};

struct Sample {
    int iteration;
    double ms;
    double residual;
};

struct ChannelResult {
    int iterations = 0;
    double initial = 0;
    double residual = 0;
    double rhs_norm = 0;
    std::string status = "converged";
    std::vector<Sample> history;

    bool stop(int step, double norm, const Options& options, Clock::time_point start);
    double tolerance(const Options& options) const {
        return std::max(options.atol, options.rtol * rhs_norm);
    }
};

struct LevelStats {
    Eigen::Index n, nnz;
    int coarse_count = 0;
    int promoted = 0;
    std::string stop_reason;
};

struct SolveResult {
    Eigen::MatrixXd X;
    std::vector<ChannelResult> channels;
    double setup_ms = 0;
    double solve_ms = 0;
    std::vector<LevelStats> levels;
};

SolveResult solve(const LinearSystem& system, const Options& options, const Domain* geometry);

enum class Direction { Forward, Backward };
using Vector = Eigen::VectorXd;
using ApplyInverse = std::function<Vector(const Vector&)>;

void sweep(const Sparse& A, const Vector& b, Vector& x, Direction direction);
ChannelResult solve_gs(const Sparse& A, const Vector& b, Vector& x, const Options& options);
ChannelResult solve_cg(const Sparse& A, const Vector& b, Vector& x, const Options& options,
                       const ApplyInverse& apply_inverse = {});
