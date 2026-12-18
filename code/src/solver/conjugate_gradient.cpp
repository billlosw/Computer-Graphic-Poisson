#include "solver.h"

ChannelResult solve_cg(const Sparse& A, const Vector& b, Vector& x, const Options& options,
                       const ApplyInverse& apply_inverse) {
    const auto start = Clock::now();
    ChannelResult stats;
    stats.rhs_norm = b.norm();
    Vector residual = b - A * x;
    if (stats.stop(0, residual.norm(), options, start)) return stats;

    Vector direction, product(b.size());
    double previous_dot = 0;
    bool restart = true;
    for (int step = 1; ; ++step) {
        const Vector z = apply_inverse ? apply_inverse(residual) : residual;
        const double dot = residual.dot(z);
        if (!std::isfinite(dot) || dot <= 0) {
            stats.status = std::isfinite(dot) ? "nonpositive_preconditioner" : "nonfinite";
            break;
        }
        if (restart) direction = z;
        else direction = z + (dot / previous_dot) * direction;
        previous_dot = dot;
        product.noalias() = A * direction;
        const double curvature = direction.dot(product);
        if (!std::isfinite(curvature) || curvature <= 0) {
            stats.status = std::isfinite(curvature) ? "nonpositive_curvature" : "nonfinite";
            break;
        }
        const double alpha = dot / curvature;
        x += alpha * direction;
        residual -= alpha * product;

        // A small recursive residual can hide roundoff. Verify it before stopping.
        double norm = residual.norm();
        restart = norm <= stats.tolerance(options) || !std::isfinite(norm);
        if (restart || options.history || step >= options.max_iter) {
            Vector actual = b - A * x;
            norm = actual.norm();
            if (restart) residual = std::move(actual);
        }
        if (stats.stop(step, norm, options, start)) return stats;
    }
    stats.residual = (b - A * x).norm();
    return stats;
}
