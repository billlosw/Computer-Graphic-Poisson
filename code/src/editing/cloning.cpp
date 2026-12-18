#include "editing.h"

EditProblem make_clone(cv::Mat source, cv::Mat target, int mode, const std::string&) {
    if (mode != 0) throw std::invalid_argument("Invalid mode");
    return {target, [source](cv::Point p, cv::Point q) {
        return source.at<cv::Vec3d>(p) - source.at<cv::Vec3d>(q);
    }};
}
