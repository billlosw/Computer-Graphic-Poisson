#include "preconditioner.h"

ApplyInverse make_ssor(const Sparse& A, double omega) {
    if (!(omega > 0 && omega < 2)) {
        throw std::invalid_argument("SSOR requires 0 < omega < 2");
    }
    const Vector diagonal = A.diagonal();
    if (!diagonal.allFinite() || diagonal.minCoeff() <= 0) {
        throw std::runtime_error("SSOR requires a finite positive diagonal");
    }
    return [&A, diagonal, omega](const Vector& residual) {
        Vector z = residual;
        // Forward solve (D + omega L)y = r, with signed entries of L.
        for (int i = 0; i < A.rows(); ++i) {
            double lower = 0;
            for (Sparse::InnerIterator entry(A,i); entry && entry.col() < i; ++entry) {
                lower += entry.value() * z[entry.col()];
            }
            z[i] = (z[i] - omega * lower) / diagonal[i];
        }
        // Back solve (D + omega L^T)z = Dy, reusing the forward solution.
        for (int i = static_cast<int>(A.rows()) - 1; i >= 0; --i) {
            double upper = 0;
            for (Sparse::InnerIterator entry(A,i); entry; ++entry) {
                if (entry.col() > i) upper += entry.value() * z[entry.col()];
            }
            z[i] -= omega * upper / diagonal[i];
        }
        z *= omega * (2 - omega);
        return z;
    };
}
