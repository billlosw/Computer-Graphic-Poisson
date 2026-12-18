#include "editing.h"

bool is_edit_operation(const std::string& operation) {
    return operation == "flatten" || operation == "illuminate" || operation == "tile" ||
           operation == "recolor" || operation == "decolor";
}

EditProblem make_edit(const std::string& operation, const cv::Mat& bg, const cv::Mat& mask) {
    if (operation == "flatten") return flatten_texture(bg, mask);
    if (operation == "illuminate") return change_illumination(bg, mask);
    if (operation == "tile") return seamless_tile(bg);
    if (operation == "recolor") return change_color(bg, false);
    if (operation == "decolor") return change_color(bg, true);
    throw std::invalid_argument("Unknown editing operation");
}
