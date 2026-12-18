#include "editing.h"
#include "image/color.h"

EditProblem change_color(const cv::Mat& bg, bool decolor) {
    if (decolor) {
        const auto gray = luminance(bg);
        cv::Mat target;
        cv::merge(std::vector<cv::Mat>{gray, gray, gray}, target);
        return make_clone(bg, target, 0, "channel");
    }
    // Keep the unclipped source even on edges crossing the selection.
    cv::Mat source;
    cv::multiply(bg, cv::Scalar(1.5, 0.5, 0.5), source);
    return make_clone(source, bg, 0, "channel");
}
