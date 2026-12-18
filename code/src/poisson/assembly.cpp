#include "assembly.h"

LinearSystem assemble(const Domain& domain, const cv::Mat& target, const Guidance& guidance) {
    const int n = static_cast<int>(domain.pixels.size());
    const int channels = target.channels();
    LinearSystem system{Sparse(n,n), Eigen::MatrixXd::Zero(n,channels),
                        Eigen::MatrixXd(n,channels)};
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(5LL * n);
    const cv::Point offsets[] = {{1,0}, {-1,0}, {0,1}, {0,-1}};
    const cv::Rect bounds({}, target.size());
    for (int row = 0; row < n; ++row) {
        const auto p = domain.pixels[row];
        const auto original = target.ptr<double>(p.y) + channels * p.x;
        for (int c = 0; c < channels; ++c) {
            system.X0(row,c) = original[c];
        }
        int degree = 0;
        for (auto offset : offsets) {
            auto q = p + offset;
            if (!bounds.contains(q)) {
                if (domain.boundary == Boundary::Bounded) continue;
                q.x = (q.x + target.cols) % target.cols;
                q.y = (q.y + target.rows) % target.rows;
            }
            ++degree;
            const int column = domain.index(q);
            if (column >= 0) {
                entries.emplace_back(row,column,-1);
            } else {
                // Known neighbors move to the right-hand side of Eq. (7).
                const auto known = target.ptr<double>(q.y) + channels * q.x;
                for (int c = 0; c < channels; ++c) {
                    system.B(row,c) += known[c];
                }
            }
            const auto difference = guidance(p,q);
            for (int c = 0; c < channels; ++c) {
                system.B(row,c) += difference[c];
            }
        }
        entries.emplace_back(row,row,degree);
    }
    system.A.setFromTriplets(entries.begin(), entries.end());
    return system;
}
