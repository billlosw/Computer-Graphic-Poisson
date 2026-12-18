#pragma once
#include "solver.h"

// The returned operator borrows A for the duration of the channel solves.
ApplyInverse make_ssor(const Sparse& A, double omega);
