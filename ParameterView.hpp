
// C++ includes
#include <iostream>

// autodiff include
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/real.hpp>
#include <autodiff/forward/real/eigen.hpp>
using namespace autodiff;

#define console std::cout


template <typename T>
struct ParameterView {
    const Eigen::Matrix<T, Eigen::Dynamic, 1>& theta;
    int offset = 0;

    /**
     * @brief Constructor initializing the view with a parameter vector.
     *
     * @param theta_ Reference to the parameter vector to parse
     */
    ParameterView(const Eigen::Matrix<T, Eigen::Dynamic, 1>& theta_)
        : theta(theta_) {
    }

    /**
     * @brief Extracts a scalar from the parameter vector.
     *
     * This method reads a single element at the current position and increments
     * the offset by 1.
     *
     * @return The scalar at the current position
     */
    T scalar() {
        return theta(offset++);
    }

    /**
     * @brief Extracts a vector from the parameter vector.
     *
     * Creates a mapped view (Eigen::Map) over n consecutive elements of the
     * parameter vector, then increments the offset by n.
     *
     * @param n Number of elements in the vector to extract
     * @return A constant Eigen::Map view over the extracted vector
     */
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>
        vector(int n) {
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>> v(
            theta.data() + offset, n
        );
        offset += n;
        return v;
    }


    /**
     * @brief Extracts a matrix from the parameter vector.
     *
     * Creates a mapped view (Eigen::Map) over nrow*ncol consecutive elements of
     * the parameter vector, organized as a matrix with dimensions (nrow, ncol).
     * The offset is incremented by nrow*ncol.
     *
     * @param nrow Number of rows in the matrix
     * @param ncol Number of columns in the matrix
     * @return A constant Eigen::Map view over the extracted matrix
     *
     * @note Elements are stored in column-major order (Eigen convention)
     */
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>
        matrix(int nrow, int ncol) {
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> M(
            theta.data() + offset, nrow, ncol
        );
        offset += nrow * ncol;
        return M;
    }
};
