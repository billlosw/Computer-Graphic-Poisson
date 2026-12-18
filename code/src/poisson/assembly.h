#pragma once
#include "domain.h"
#include <Eigen/SparseCore>
#include <functional>

using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using Guidance = std::function<cv::Vec3d(cv::Point, cv::Point)>;

struct LinearSystem {
    Sparse A;
    Eigen::MatrixXd B;
    Eigen::MatrixXd X0;
};

LinearSystem assemble(const Domain& domain, const cv::Mat& target, const Guidance& guidance);
