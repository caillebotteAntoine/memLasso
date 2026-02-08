
#pragma once
#ifndef PVIEW_H
#define PVIEW_H

#include "utils.hpp"

#include <autodiff/forward/real/eigen.hpp>
using namespace autodiff;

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

    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>
        cov(int n) {
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> C =
            Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Zero(n, n);

        for (int i = 0; i < n; ++i) {
            C(i, i) = theta(offset++);
        }

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                C(i, j) = theta(offset);
                C(j, i) = theta(offset++);
            }
        }
        return C;
    }


    /**
 * @brief Extracts an upper triangular matrix with exponentiated diagonal.
 *
 * Constructs an upper triangular matrix from the parameter vector. The number
 * of parameters needed is n*(n+1)/2 (diagonal + upper triangle).
 * Diagonal elements are exponentiated to ensure positivity.
 *
 * @param n Size of the square matrix (n×n)
 * @return An upper triangular matrix with exp(diagonal elements)
 *
 * @note Storage order: diagonal first, then row by row above diagonal
 *       Example for n=3: [diag0, diag1, diag2, (0,1), (0,2), (1,2)]
 */
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>
        upper_triangular(int n) {
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> L =
            Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Zero(n, n);

        for (int i = 0; i < n; ++i) {
            L(i, i) = autodiff::detail::exp(exp(theta(offset++)));
        }

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                L(i, j) = theta(offset++);
            }
        }

        return L;
    }
};


#endif // PVIEW_H