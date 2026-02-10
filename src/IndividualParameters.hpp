#pragma once
#ifndef IPARAMETERS_H
#define IPARAMETERS_H

#include "utils.hpp"

#include "ValueHolder.hpp"

#include "CSVLogger.hpp"

class Model;

class IndividualParameters : public ValueHolder {
private:
	static size_t total_id;
    size_t id;
    std::vector <int> sizes;
    Eigen::VectorXd value;
    std::vector <Eigen::VectorXd> data;

    int n_acceptance, n_iterations;
    double proposal_sd;
	Model* _model = nullptr;

    void propose();
    void set_value(const Eigen::VectorXd& x);

    CSVLogger logger;

public:
    // Interdire la copie
    IndividualParameters(const IndividualParameters&) = delete;
    IndividualParameters& operator=(const IndividualParameters&) = delete;

    // Permettre le déplacement
    IndividualParameters(IndividualParameters&&) = default;
    IndividualParameters& operator=(IndividualParameters&&) = default;

    IndividualParameters(
        Model* model,
        double x,
        std::vector<std::vector<int>> individual_mapping);

    ~IndividualParameters() { _model = nullptr; };

    void next(const int i) override;

    void simulate();
    void adapt_proposal_variance();

    size_t length() const { return value.size(); }
    const Eigen::VectorXd& get_value() const { return value; }

};

autodiff::real logdet(const Eigen::Matrix<autodiff::real, Eigen::Dynamic, Eigen::Dynamic>& X);

// https://en.wikipedia.org/wiki/Multivariate_normal_distribution
autodiff::VectorXreal LogGaussianDensity(
    const Eigen::MatrixXd& x,
    const autodiff::VectorXreal& mean,
    const autodiff::MatrixXreal& cov
);

#endif // IPARAMETERS_H