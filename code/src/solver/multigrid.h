#pragma once
#include "solver.h"
#include <Eigen/SparseCholesky>
#include <memory>

struct GridLevel {
    Sparse A, P;
    std::vector<cv::Point> pixels;
    LevelStats stats;
};

struct Hierarchy {
    std::vector<GridLevel> levels;
    std::unique_ptr<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>> factor;
    int smooth;
};

Hierarchy build_hierarchy(const Sparse& A, const Domain& domain, const Options& options,
                          int coarse_limit = 256);
void v_cycle(const Hierarchy& hierarchy, size_t level, const Vector& b, Vector& x);
SolveResult solve_multigrid(const LinearSystem& system, const Options& options, const Domain& domain);
