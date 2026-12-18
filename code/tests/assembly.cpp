#include "solver/solver.h"
#include "image/image_io.h"
#include <fstream>
#include <iostream>

void require(bool condition) {
    if (!condition) throw std::runtime_error("Unexpected assembly");
}

int main(int argc, char** argv) try {
    cv::Mat mask = cv::Mat::zeros(3,4,CV_8U);
    cv::Mat target(3,4,CV_64F,cv::Scalar(10));
    mask.at<uchar>(1,1) = 255;
    auto assemble_test = [&](double value = 0) {
        return assemble(build_domain(mask), target, [value](cv::Point, cv::Point) {
            return cv::Vec3d(value,0,0);
        });
    };
    target.at<double>(0,1) = 20;
    target.at<double>(1,2) = 30;
    target.at<double>(2,1) = 40;
    auto center = assemble_test();
    require(center.A.coeff(0,0) == 4 && center.B(0,0) == 100);
    require(assemble_test(2).B(0,0) == 108);
    target.setTo(10);
    mask.at<uchar>(1,2) = 255;
    auto pair = assemble_test();
    require(pair.A.coeff(0,1) == -1 && pair.A.coeff(1,0) == -1);
    require(pair.B.isConstant(30) && pair.A.diagonal().isConstant(4));
    mask.setTo(0);
    mask.at<uchar>(0,0) = mask.at<uchar>(0,2) = 255;
    auto edge = assemble_test();
    require(edge.A.nonZeros() == 2 && edge.A.coeff(0,0) == 2 && edge.A.coeff(1,1) == 3);
    mask.setTo(255);
    mask.at<uchar>(1,1) = 0;
    auto hole = assemble_test();
    require(hole.B.sum() == 40);
    mask.setTo(0);
    require(assemble_test().A.rows() == 0);
    mask.setTo(255);
    bool rejected = false;
    try { build_domain(mask); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
    std::ofstream csv("01_assembly.csv");
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv << "case,row,col,A,B,X\n";
    auto record = [&](const char* name, const LinearSystem& system, double expected) {
        const auto result = solve(system, {}, nullptr);
        require(result.X.isConstant(expected, 1e-12));
        for (int i = 0; i < system.A.rows(); ++i) {
            for (int j = 0; j < system.A.cols(); ++j) {
                csv << name << ',' << i << ',' << j << ',' << system.A.coeff(i,j)
                    << ',' << system.B(i,0) << ',' << result.X(i,0) << '\n';
            }
        }
    };
    record("center", center, 25);
    record("pair", pair, 10);
    record("edge", edge, 10);
    record("hole", hole, 10);
    if (argc > 1) {
        const int counts[] = {40818,10985,287317,622202,3063,299788,349976,36403};
        int cases = 0;
        for (const auto& entry : std::filesystem::directory_iterator(argv[1])) {
            auto dir = entry.path();
            if (!std::filesystem::exists(dir/"mask.png")) continue;
            const auto bg = read_rgb(dir/"bg.png");
            auto domain = build_domain(read_mask(dir/"mask.png",bg.size()));
            auto system = assemble(domain,bg,[](cv::Point,cv::Point){ return cv::Vec3d(); });
            const auto& A = system.A;
            require(A.rows() == counts[std::stoi(dir.filename().string())-1]);
            require(A.nonZeros() <= 5*A.rows() && A.isApprox(Sparse(A.transpose())));
            require((A * Eigen::VectorXd::Ones(A.rows())).minCoeff() >= 0);
            ++cases;
        }
        require(cases == 8);
    }
} catch (const std::exception& error) {
    std::cerr << error.what();
    return 1;
}
