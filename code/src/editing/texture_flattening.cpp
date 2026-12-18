#include "editing.h"
#include "image/color.h"

EditProblem flatten_texture(const cv::Mat& bg, const cv::Mat& mask) {
    cv::Mat1b strokes = (luminance(bg) < 100.0) & mask;
    return {bg, [bg, strokes](cv::Point p, cv::Point q) {
        // Eq. (15): only edges incident to a pencil stroke retain their difference.
        if (!strokes(p) && !strokes(q)) return cv::Vec3d();
        return bg.at<cv::Vec3d>(p) - bg.at<cv::Vec3d>(q);
    }};
}
