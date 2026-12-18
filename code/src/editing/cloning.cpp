#include "editing.h"

EditProblem make_clone(cv::Mat source, cv::Mat target, int mode, const std::string& mixed) {
    if (mixed != "channel" && mixed != "rgb") throw std::invalid_argument("Invalid mixing rule");
    return {target, [source,target,mode,vector_mode = mixed=="rgb"](cv::Point p, cv::Point q) {
        auto gradient = source.at<cv::Vec3d>(p) - source.at<cv::Vec3d>(q);
        if (mode == 0) return gradient;
        const auto bg = target.at<cv::Vec3d>(p) - target.at<cv::Vec3d>(q);
        if (vector_mode) {
            return bg.dot(bg) > gradient.dot(gradient) ? bg : gradient;
        }
        // Eq. (13) selects the signed difference, with ties going to the source.
        for (int c = 0; c < 3; ++c) {
            if (std::abs(bg[c]) > std::abs(gradient[c])) gradient[c] = bg[c];
        }
        return gradient;
    }};
}
