#include "editing.h"
#include "image/color.h"
#include <cmath>

static double mean_difference(const cv::Mat1d& log_y, const cv::Mat& mask) {
    double sum = 0;
    size_t count = 0;
    const cv::Point offsets[] = {{1,0}, {0,1}};
    const cv::Rect bounds({}, mask.size());
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            const cv::Point p(x,y);
            if (!mask.at<uchar>(p)) continue;
            // Count each interior edge once, including flat edges.
            for (const auto& offset : offsets) {
                const auto q = p + offset;
                if (bounds.contains(q) && mask.at<uchar>(q)) {
                    sum += std::abs(log_y(p) - log_y(q));
                    ++count;
                }
            }
        }
    }
    return count ? sum / count : 0.0;
}

EditProblem change_illumination(const cv::Mat& bg, const cv::Mat& mask) {
    cv::Mat1d log_y = luminance(bg);
    cv::max(log_y, 1e-6, log_y);
    cv::log(log_y, log_y);
    const double mean = mean_difference(log_y, mask);
    return {log_y, [log_y, mean](cv::Point p, cv::Point q) {
        const double d = log_y(p) - log_y(q);
        if (d == 0) return cv::Vec3d();
        // Eq. (16) evaluated on a signed log-luminance difference.
        return cv::Vec3d(d * std::pow(mean / std::abs(d), 0.2), 0, 0);
    }};
}

cv::Mat restore_rgb(const std::string& operation, const cv::Mat& bg, const cv::Mat& field,
                    const cv::Mat& mask) {
    if (operation != "illuminate") return field;
    const auto original = luminance(bg);
    cv::Mat rgb = bg.clone();
    for (int y = 0; y < bg.rows; ++y) {
        for (int x = 0; x < bg.cols; ++x) {
            if (!mask.at<uchar>(y,x) || original(y,x) == 0) continue;
            const double scale = std::exp(field.at<double>(y,x)) / original(y,x);
            rgb.at<cv::Vec3d>(y,x) *= scale;
        }
    }
    return rgb;
}
