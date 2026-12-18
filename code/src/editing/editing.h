#pragma once
#include "poisson/assembly.h"

struct EditProblem {
    cv::Mat target;
    Guidance guidance;
    Boundary boundary = Boundary::Bounded;
};

EditProblem make_clone(cv::Mat source, cv::Mat target, int mode, const std::string& mixed);
