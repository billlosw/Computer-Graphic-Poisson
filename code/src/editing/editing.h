#pragma once
#include "poisson/assembly.h"

struct EditProblem {
    cv::Mat target;
    Guidance guidance;
    Boundary boundary = Boundary::Bounded;
    cv::Mat1b interior;

    const cv::Mat& solve_mask(const cv::Mat& input) const {
        if (interior.empty()) return input;
        return interior;
    }
};

EditProblem make_clone(cv::Mat source, cv::Mat target, int mode, const std::string& mixed);
bool is_edit_operation(const std::string& operation);
EditProblem flatten_texture(const cv::Mat& bg, const cv::Mat& mask);
EditProblem change_illumination(const cv::Mat& bg, const cv::Mat& mask);
EditProblem seamless_tile(const cv::Mat& bg);
EditProblem change_color(const cv::Mat& bg, bool decolor);
EditProblem make_edit(const std::string& operation, const cv::Mat& bg, const cv::Mat& mask);
cv::Mat restore_rgb(const std::string& operation, const cv::Mat& bg, const cv::Mat& field,
                    const cv::Mat& mask);
