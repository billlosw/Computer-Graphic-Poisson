#include "poisson/reconstruction.h"
#include "editing/editing.h"

int main() {
    cv::Mat bg(5,5,CV_64FC3);
    cv::randu(bg,0,150);
    cv::Mat mask = cv::Mat::zeros(5,5,CV_8U);
    for (int offset : {0,20}) {
        cv::Mat fg = bg + cv::Scalar::all(offset);
        auto problem = make_clone(fg,bg,0,"channel");
        for (auto region : {cv::Rect(),cv::Rect(1,1,3,3)}) {
            mask.setTo(0);
            mask(region).setTo(255);
            auto result = reconstruct(problem,mask,{});
            if (cv::norm(result.field,bg,cv::NORM_INF) > 1e-10) return 1;
        }
    }
    for (int n : {1,2}) {
        LinearSystem system{Sparse(n,n),Eigen::MatrixXd::Constant(n,1,n==1 ? 100 : 30),
                            Eigen::MatrixXd::Zero(n,1)};
        system.A.setIdentity();
        system.A *= 4;
        if (n==2) {
            system.A.coeffRef(0,1) = -1;
            system.A.coeffRef(1,0) = -1;
        }
        auto result = solve(system,{},nullptr);
        if (!result.X.isConstant(n==1 ? 25 : 10,1e-12)) return 2;
        if (result.channels.front().residual > 1e-10) return 3;
    }
}
