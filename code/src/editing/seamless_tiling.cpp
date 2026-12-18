#include "editing.h"

static bool crosses_cut(int a, int b, int size) {
    return std::min(a,b) == size / 2 - 1 && std::max(a,b) == size / 2;
}

EditProblem seamless_tile(const cv::Mat& bg) {
    // The sample is already shifted by half a period in both directions.
    return {bg, [bg](cv::Point p, cv::Point q) {
        if (crosses_cut(p.x, q.x, bg.cols) || crosses_cut(p.y, q.y, bg.rows)) {
            return cv::Vec3d();
        }
        return bg.at<cv::Vec3d>(p) - bg.at<cv::Vec3d>(q);
    }, Boundary::Periodic};
}
