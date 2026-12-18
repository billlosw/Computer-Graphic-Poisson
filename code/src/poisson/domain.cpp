#include "domain.h"

Domain build_domain(const cv::Mat& mask, Boundary boundary) {
    Domain domain{cv::Mat1i(mask.size(), -1), {}, boundary};
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            if (mask.at<uchar>(y,x) == 255) {
                domain.index(y,x) = static_cast<int>(domain.pixels.size());
                domain.pixels.emplace_back(x,y);
            }
        }
    }
    if (domain.pixels.size() == mask.total()) {
        throw std::invalid_argument("The mask leaves no Dirichlet boundary");
    }
    return domain;
}
