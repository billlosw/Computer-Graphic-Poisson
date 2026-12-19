#include "editing.h"

static void average_pair(cv::Mat first, cv::Mat second) {
    cv::addWeighted(first, 0.5, second, 0.5, 0., first);
    first.copyTo(second);
}

EditProblem seamless_tile(const cv::Mat& bg) {
    // After the half-period shift, opposite edges meet at the center.
    // Periodic neighbors at the outer edges keep the original interior connected.
    cv::Mat target = bg.clone();
    cv::Mat1b interior(bg.size(), uchar(255));
    const int x = bg.cols / 2;
    const int y = bg.rows / 2;
    if (x > 0) {
        average_pair(target.col(x-1), target.col(x));
        interior.colRange(x-1, x+1).setTo(0);
    }
    if (y > 0) {
        // The four intersections now share the mean of all four corners.
        average_pair(target.row(y-1), target.row(y));
        interior.rowRange(y-1, y+1).setTo(0);
    }
    if (bg.cols == 1 || bg.rows == 1) interior.setTo(0);

    // Keep the original differences even on edges incident to fixed pixels.
    auto problem = make_clone(bg, target, 0, "channel");
    problem.boundary = Boundary::Periodic;
    problem.interior = interior;
    return problem;
}
