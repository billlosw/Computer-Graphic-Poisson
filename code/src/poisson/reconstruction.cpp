#include "reconstruction.h"

EditResult reconstruct(const EditProblem& problem, const cv::Mat& mask, const Options& options) {
    EditResult result;
    auto start = Clock::now();
    auto domain = build_domain(problem.solve_mask(mask),problem.boundary);
    result.domain_ms = elapsed_ms(start);
    result.n = static_cast<int>(domain.pixels.size());
    result.field = problem.target.clone();
    if (result.n == 0) return result;
    start = Clock::now();
    auto system = assemble(domain,problem.target,problem.guidance);
    result.assembly_ms = elapsed_ms(start);
    result.nnz = static_cast<int>(system.A.nonZeros());
    result.solution = solve(system,options,&domain);
    for (int i = 0; i < result.n; ++i) {
        const auto p = domain.pixels[i];
        auto pixel = result.field.ptr<double>(p.y) + p.x * result.field.channels();
        for (int c = 0; c < result.field.channels(); ++c) {
            pixel[c] = result.solution.X(i,c);
        }
    }
    return result;
}
