#include "image/image_io.h"
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

namespace fs = std::filesystem;

int main() {
    const fs::path dir = "image_io_test";
    fs::create_directories(dir);
    const auto image = dir / "test.png";
    if (cv::getVersionMajor() != 4) {
        throw std::runtime_error("Unexpected OpenCV version");
    }
    cv::Mat colors(1, 6, CV_64FC3);
    const cv::Vec3d samples[] = {{255,0,0}, {0,255,0}, {0,0,255}, {0,0,0},
                                 {255,255,255}, {-1,12.6,256}};
    for (int i = 0; i < colors.cols; ++i) {
        colors.at<cv::Vec3d>(0,i) = samples[i];
    }
    write_rgb(image, colors);
    if (cv::imread(image.string()).at<cv::Vec3b>(0,0) != cv::Vec3b(0,0,255)) {
        throw std::runtime_error("RGB channel order");
    }
    colors.at<cv::Vec3d>(0,5) = {0,13,255};
    if (cv::norm(read_rgb(image), colors, cv::NORM_INF) != 0) {
        throw std::runtime_error("PNG round trip");
    }
    write_rgb(dir / "test.jpg", colors);
    if (read_rgb(dir / "test.jpg").size() != colors.size()) {
        throw std::runtime_error("JPEG size");
    }
    const auto mask = dir / "mask.png";
    cv::imwrite(mask.string(), cv::Mat(2,2,CV_8U,cv::Scalar(128)));
    for (const auto& path : {mask, image, dir / "missing.png"}) {
        try {
            read_mask(path, path == image ? colors.size() : cv::Size(2,2));
        } catch (const std::exception&) {
            continue;
        }
        throw std::runtime_error("Accepted invalid mask");
    }
    cv::imwrite(mask.string(), cv::Mat::zeros(2,2,CV_8U));
    read_mask(mask, {2,2});
    try {
        read_mask(mask, {3,2});
    } catch (const std::exception&) {
        return 0;
    }
    throw std::runtime_error("Accepted incorrect mask size");
}
