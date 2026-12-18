#pragma once
#include "solver/solver.h"
#include "editing/editing.h"

struct EditResult {
    cv::Mat field;
    SolveResult solution;
    int n = 0;
    int nnz = 0;
    double domain_ms = 0;
    double assembly_ms = 0;
};

EditResult reconstruct(const EditProblem& problem, const cv::Mat& mask, const Options& options);
