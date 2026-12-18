#pragma once
#include <opencv2/core.hpp>

enum class Boundary { Bounded, Periodic };

struct Domain {
    cv::Mat1i index;
    std::vector<cv::Point> pixels;
    Boundary boundary;
};

Domain build_domain(const cv::Mat& mask, Boundary boundary = Boundary::Bounded);
