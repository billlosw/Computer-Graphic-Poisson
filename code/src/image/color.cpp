#include "color.h"

cv::Mat1d luminance(const cv::Mat& rgb) {
    cv::Mat1d gray;
    cv::transform(rgb, gray, cv::Matx13d(0.299, 0.587, 0.114));
    return gray;
}
