#pragma once
#ifndef IPARAMETERS_H
#define IPARAMETERS_H

#include "utils.hpp"

#include "src/ValueHolder.hpp"
#include <Eigen/Cholesky> // Ajouté pour LLT

class IndividualParameters : ValueHolder {
private:
    std::vector <int> sizes;
    Eigen::VectorXd value;
    std::vector <Eigen::VectorXd> data;

public:
    IndividualParameters(
        double x,
        std::vector<std::vector<int>> individual_mapping);

    void next(const int i) override;

    size_t length() const { return value.size(); }
	Eigen::VectorXd get_value() const { return value; }
};

autodiff::real logdet(const Eigen::Matrix<autodiff::real, Eigen::Dynamic, Eigen::Dynamic>& X);

// https://en.wikipedia.org/wiki/Multivariate_normal_distribution
autodiff::VectorXreal LogGaussianDensity(
    std::vector<IndividualParameters>& parameters,
    const autodiff::VectorXreal& mean,
    const autodiff::MatrixXreal& cov
);

#endif // IPARAMETERS_H