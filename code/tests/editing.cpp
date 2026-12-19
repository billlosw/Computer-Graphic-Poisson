#include "poisson/reconstruction.h"

#include <iostream>

int main(int, char** argv) try {
    std::string operation = argv[1];
    cv::Mat bg(4,4,CV_64FC3,cv::Scalar(100,100,100));
    cv::Mat1b mask(4,4,uchar(0));
    mask.row(1).setTo(255);
    cv::Point a(0,1), b(1,1), c(2,1);
    bg.at<cv::Vec3d>(a) = {99,99,99};
    bg.at<cv::Vec3d>(c) = {150,150,150};
    bg.at<cv::Vec3d>(0,0) = {200,0,0};
    auto problem = make_edit(operation,bg,mask);
    if (operation == "flatten") {
        if (problem.guidance(a,b)[0] != -1 || problem.guidance(b,c)[0] != 0) return 1;
    } else if (operation == "tile") {
        auto repaired = reconstruct(problem, mask, {});
        if (repaired.n != 4 || repaired.field.at<cv::Vec3d>(b)[0] != 112.5 ||
            repaired.field.at<cv::Vec3d>(c)[0] != 112.5) return 2;
        if (problem.guidance(b,c)[0] != -50 || problem.guidance(a,b) != -problem.guidance(b,a)) return 11;
        auto domain = build_domain(problem.solve_mask(mask), problem.boundary);
        auto system = assemble(domain, problem.target, problem.guidance);
        if (system.A.coeff(0,1) != -1 || system.A.coeff(0,2) != -1 ||
            !system.A.isApprox(Sparse(system.A.transpose()))) return 3;
        // Preserving every difference also preserves the original seam.
        auto original = make_clone(bg, bg, 0, "channel");
        original.boundary = Boundary::Periodic;
        auto baseline = reconstruct(original, mask, {}).field;
        if (cv::norm(baseline, bg, cv::NORM_INF) > 1e-10) return 10;
        if (repaired.field.at<cv::Vec3d>(a)[0] != 99.5) return 12;

        // A shifted bilinear field has zero interior Laplacian and constant paired edges.
        cv::Mat ramp(6, 8, CV_64FC3);
        for (int y = 0; y < ramp.rows; ++y) {
            for (int x = 0; x < ramp.cols; ++x) {
                double u = (x + 4) % 8 - 3.5;
                double v = (y + 3) % 6 - 2.5;
                ramp.at<cv::Vec3d>(y,x) = cv::Vec3d::all(100 + u*v);
            }
        }
        cv::Mat1b empty(ramp.size(), uchar(0));
        auto flat = reconstruct(make_edit("tile", ramp, empty), empty, {});
        cv::Mat expected(ramp.size(), CV_64FC3, cv::Scalar::all(100));
        if (flat.n != 24 || cv::norm(flat.field, expected, cv::NORM_INF) > 1e-10) return 13;
    } else if (operation == "recolor") {
        if (problem.guidance({0,0},a)[0] != 151.5) return 4;
    } else if (operation == "decolor") {
        auto pixel = problem.target.at<cv::Vec3d>(0,0);
        if (pixel[0] != pixel[1] || pixel[1] != pixel[2]) return 5;
    } else {
        auto result = reconstruct(problem,mask,{});
        if (result.field.channels() != 1 || !cv::checkRange(result.field)) return 7;
        auto restored = restore_rgb(operation,bg,result.field,mask);
        if (restored.at<cv::Vec3d>(0,0) != bg.at<cv::Vec3d>(0,0)) return 8;
        for (double value : {0.,100.}) {
            bg.setTo(cv::Scalar::all(value));
            auto flat = make_edit(operation,bg,mask);
            auto field = reconstruct(flat,mask,{}).field;
            auto rgb = restore_rgb(operation,bg,field,mask);
            if (!cv::checkRange(rgb) || cv::norm(rgb,bg,cv::NORM_INF)>1e-8) return 6;
        }
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 9;
}
