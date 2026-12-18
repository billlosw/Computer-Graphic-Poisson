#include "image_io.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fs = std::filesystem;

cv::Mat read_rgb(const fs::path& path) {
    cv::Mat bgr = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (bgr.empty()) {
        throw std::runtime_error("Cannot read image: " + path.string());
    }
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_64F);
    return rgb;
}

cv::Mat read_mask(const fs::path& path, cv::Size size) {
    cv::Mat mask = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (mask.empty() || mask.size() != size || mask.type() != CV_8UC1 ||
        cv::countNonZero((mask != 0) & (mask != 255))) {
        throw std::runtime_error("Expected a matching 8-bit binary mask: " + path.string());
    }
    return mask;
}

void write_rgb(const fs::path& path, const cv::Mat& rgb) {
    if (rgb.type() != CV_64FC3 || !cv::checkRange(rgb)) {
        throw std::runtime_error("Invalid RGB result");
    }
    cv::Mat bgr(rgb.size(), CV_8UC3);
    for (int y = 0; y < rgb.rows; ++y) {
        for (int x = 0; x < rgb.cols; ++x) {
            const auto& pixel = rgb.at<cv::Vec3d>(y,x);
            auto& output = bgr.at<cv::Vec3b>(y,x);
            for (int c = 0; c < 3; ++c) {
                output[2-c] = static_cast<uchar>(std::clamp(std::round(pixel[c]), 0.0, 255.0));
            }
        }
    }
    if (!cv::imwrite(path.string(), bgr)) {
        throw std::runtime_error("Cannot write output: " + path.string());
    }
}
