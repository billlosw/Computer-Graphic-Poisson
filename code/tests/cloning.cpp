#include "editing/editing.h"

int main() {
    cv::Mat source = cv::Mat::zeros(1,2,CV_64FC3);
    cv::Mat target = source.clone();
    cv::Point p(0,0), q(1,0);
    source.at<cv::Vec3d>(p) = {10,-2,4};
    target.at<cv::Vec3d>(p) = {-3,8,-4};
    auto channel = make_clone(source,target,1,"channel");
    auto rgb = make_clone(source,target,1,"rgb");
    if (channel.guidance(p,q) != cv::Vec3d(10,8,4)) return 1;
    if (channel.guidance(q,p) != -channel.guidance(p,q)) return 2;
    if (rgb.guidance(p,q) != source.at<cv::Vec3d>(p)) return 3;
    cv::Mat1b mask(1,2,uchar(0));
    mask(p) = 255;
    auto domain = build_domain(mask);
    auto normal = make_clone(source,target,0,"channel");
    if (!assemble(domain,target,normal.guidance).A.isApprox(
        assemble(domain,target,channel.guidance).A)) return 4;
}
