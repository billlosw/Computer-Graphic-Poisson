#pragma once
#include <filesystem>
#include <opencv2/core.hpp>

cv::Mat read_rgb(const std::filesystem::path& path);
cv::Mat read_mask(const std::filesystem::path& path, cv::Size size);
void write_rgb(const std::filesystem::path& path, const cv::Mat& rgb);
