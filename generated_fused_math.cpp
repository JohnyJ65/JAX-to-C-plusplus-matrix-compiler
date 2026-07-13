#include <iostream>
#include <vector>
#include <cmath>

std::vector<double> jax_array_func(const std::vector<double>& x0, const std::vector<double>& x1) {
    // Allocate memory ONLY for the final output array
    std::vector<double> x4(100);
    for (int i = 0; i < 100; ++i) {
        x4[i] = ((std::sin(x0[i]) * x1[i]) + 5.0);
    }

    return x4;
}

int main() {
    std::vector<double> x0(100, 1.0);
    std::vector<double> x1(100, 2.0);
    std::vector<double> result = jax_array_func(x0, x1);
    std::cout << "First element output: " << result[0] << std::endl;
    return 0;
}