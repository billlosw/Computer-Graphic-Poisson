#include "multigrid.h"

// Flood only the interpolation cell. A path around a distant end of a slit
// does not make the opposite bank a valid interpolation neighbor.
static void mark_reachable(const Domain& domain, cv::Point p, const cv::Rect& cell,
                           int row, std::vector<int>& visited, std::vector<cv::Point>& queue) {
    const cv::Point offsets[] = {{1,0}, {-1,0}, {0,1}, {0,-1}};
    queue.clear();
    queue.push_back(p);
    visited[domain.index(p)] = row;
    for (size_t i = 0; i < queue.size(); ++i) {
        for (auto offset : offsets) {
            const auto q = queue[i] + offset;
            if (!cell.contains(q)) continue;
            const int id = domain.index(q);
            if (id < 0 || visited[id] == row) continue;
            visited[id] = row;
            queue.push_back(q);
        }
    }
}

static std::vector<cv::Point> interpolate(GridLevel& fine, const Domain& domain, int spacing) {
    std::vector<cv::Point> coarse;
    std::vector<int> column(domain.pixels.size(), -1);
    for (auto p : fine.pixels) {
        if (p.x % spacing == 0 && p.y % spacing == 0) {
            column[domain.index(p)] = static_cast<int>(coarse.size());
            coarse.push_back(p);
        }
    }

    std::vector<int> visited(domain.pixels.size(), -1);
    std::vector<cv::Point> queue;
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(3 * fine.pixels.size());
    const cv::Rect bounds({}, domain.index.size());
    for (int row = 0; row < fine.A.rows(); ++row) {
        const auto p = fine.pixels[row];
        const int injection = column[domain.index(p)];
        if (injection >= 0) {
            entries.emplace_back(row, injection, 1.);
            continue;
        }
        const int left = p.x - p.x % spacing;
        const int top = p.y - p.y % spacing;
        const cv::Rect cell(left, top, spacing + 1, spacing + 1);
        const cv::Point corners[] = {{left,top}, {left+spacing,top},
                                     {left,top+spacing}, {left+spacing,top+spacing}};
        double weights[4] = {};
        double sum = 0;
        bool marked = false;
        for (int k = 0; k < 4; ++k) {
            const auto q = corners[k];
            if (!bounds.contains(q)) continue;
            const int id = domain.index(q);
            if (id < 0 || column[id] < 0) continue;
            const double wx = spacing - std::abs(p.x - q.x);
            const double wy = spacing - std::abs(p.y - q.y);
            if (wx * wy == 0) continue;
            if (!marked) {
                mark_reachable(domain, p, cell & bounds, row, visited, queue);
                marked = true;
            }
            if (visited[id] != row) continue;
            weights[k] = wx * wy;
            sum += weights[k];
        }
        if (sum == 0) {
            // Promoted pixels own a column but are not regular cell corners.
            entries.emplace_back(row, static_cast<int>(coarse.size()), 1.);
            coarse.push_back(p);
            ++fine.stats.promoted;
            continue;
        }
        for (int k = 0; k < 4; ++k) {
            if (weights[k] > 0) {
                entries.emplace_back(row, column[domain.index(corners[k])], weights[k] / sum);
            }
        }
    }
    fine.stats.coarse_count = static_cast<int>(coarse.size());
    if (coarse.size() < fine.pixels.size()) {
        fine.P.resize(fine.A.rows(), fine.stats.coarse_count);
        fine.P.setFromTriplets(entries.begin(), entries.end());
    }
    return coarse;
}

Hierarchy build_hierarchy(const Sparse& A, const Domain& domain, const Options& options,
                          int coarse_limit) {
    if (options.levels < 1 || options.smooth < 1 || A.rows() == 0 ||
        A.rows() != domain.pixels.size() || A.cols() != A.rows()) {
        throw std::invalid_argument("Invalid multigrid parameters or geometry");
    }
    Hierarchy hierarchy;
    hierarchy.smooth = options.smooth;
    auto& levels = hierarchy.levels;
    levels.push_back({A, {}, domain.pixels, {}});
    // Keep original coordinates and double the stride to preserve promoted points.
    int spacing = 2;
    for (;;) {
        auto& fine = levels.back();
        auto& stats = fine.stats;
        stats.n = fine.A.rows();
        stats.nnz = fine.A.nonZeros();
        if (stats.n <= coarse_limit) stats.stop_reason = "coarse_limit";
        else if (levels.size() >= options.levels) stats.stop_reason = "level_limit";
        if (!stats.stop_reason.empty()) break;
        auto pixels = interpolate(fine, domain, spacing);
        if (pixels.size() == fine.pixels.size()) {
            stats.stop_reason = "no_reduction";
            break;
        }
        const Sparse AP = fine.A * fine.P;
        Sparse coarse = fine.P.transpose() * AP;
        coarse.prune(0.);
        levels.push_back({std::move(coarse), {}, std::move(pixels), {}});
        spacing *= 2;
    }
    auto factor = std::make_unique<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>();
    factor->compute(levels.back().A);
    if (factor->info() != Eigen::Success || factor->vectorD().minCoeff() <= 0) {
        throw std::runtime_error("Coarse LDLT factorization failed");
    }
    hierarchy.factor = std::move(factor);
    return hierarchy;
}

void v_cycle(const Hierarchy& hierarchy, size_t level, const Vector& b, Vector& x) {
    const auto& grid = hierarchy.levels[level];
    if (level + 1 == hierarchy.levels.size()) {
        x = hierarchy.factor->solve(b);
        return;
    }
    for (int i = 0; i < hierarchy.smooth; ++i) sweep(grid.A, b, x, Direction::Forward);
    const Vector residual = b - grid.A * x;
    const Vector restricted = grid.P.transpose() * residual;
    Vector error = Vector::Zero(restricted.size());
    v_cycle(hierarchy, level + 1, restricted, error);
    x += grid.P * error;
    for (int i = 0; i < hierarchy.smooth; ++i) sweep(grid.A, b, x, Direction::Backward);
}

SolveResult solve_multigrid(const LinearSystem& system, const Options& options, const Domain& domain) {
    SolveResult result;
    const auto setup = Clock::now();
    const auto hierarchy = build_hierarchy(system.A, domain, options);
    result.setup_ms = elapsed_ms(setup);
    for (const auto& level : hierarchy.levels) result.levels.push_back(level.stats);
    const auto start = Clock::now();
    result.X.resizeLike(system.X0);
    for (int c = 0; c < system.B.cols(); ++c) {
        const auto channel_start = Clock::now();
        const Vector b = system.B.col(c);
        Vector x = system.X0.col(c);
        ChannelResult stats;
        stats.rhs_norm = b.norm();
        for (int step = 0; ; ++step) {
            const double norm = (b - system.A * x).norm();
            if (stats.stop(step, norm, options, channel_start)) break;
            if (step == 1 && hierarchy.levels.size() == 1) {
                stats.status = "direct_residual";
                break;
            }
            v_cycle(hierarchy, 0, b, x);
        }
        result.X.col(c) = x;
        result.channels.push_back(std::move(stats));
    }
    result.solve_ms = elapsed_ms(start);
    return result;
}
