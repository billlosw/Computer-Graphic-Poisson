#include "solver.h"

void sweep(const Sparse& A, const Vector& b, Vector& x, Direction direction) {
    const int increment = direction == Direction::Forward ? 1 : -1;
    const int first = direction == Direction::Forward ? 0 : static_cast<int>(A.rows()) - 1;
    for (int row = first; row >= 0 && row < A.rows(); row += increment) {
        double diagonal = 0;
        double rhs = b[row];
        // Updates to previously visited rows are visible immediately.
        for (Sparse::InnerIterator entry(A, row); entry; ++entry) {
            if (entry.col() == row) diagonal = entry.value();
            else rhs -= entry.value() * x[entry.col()];
        }
        if (diagonal == 0) throw std::runtime_error("Zero diagonal in Gauss-Seidel");
        x[row] = rhs / diagonal;
    }
}

ChannelResult solve_gs(const Sparse& A, const Vector& b, Vector& x, const Options& options) {
    const auto start = Clock::now();
    ChannelResult stats;
    stats.rhs_norm = b.norm();
    for (int step = 0; ; ++step) {
        const double norm = (b - A * x).norm();
        if (stats.stop(step, norm, options, start)) return stats;
        sweep(A, b, x, Direction::Forward);
    }
}
