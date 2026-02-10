#pragma once
#ifndef GRADEX_H
#define GRADEX_H


#include "utils.hpp"

#include "ParameterView.hpp"
#include "IndividualParameters.hpp"

constexpr int P = 3;
constexpr int N = 300;
constexpr int J = 8;

void gen_data(
	Eigen::VectorXd& y,
	std::vector<int>& J_mapping,
	std::vector<int>& N_mapping,
	Eigen::MatrixXd& X,
	Eigen::VectorXd& time
);


autodiff::VectorXreal m(
	const autodiff::VectorXreal& a,
	const autodiff::VectorXreal& b,
	const autodiff::VectorXreal& ti
);

autodiff::real likelihood(
	//const VectorXreal& beta,
	const autodiff::VectorXreal& theta,
	//const VectorXreal& Xi,
	const Eigen::VectorXd& yi,
	const Eigen::VectorXd& ti,
	const Eigen::VectorXd& a,
	const Eigen::VectorXd& b
);

autodiff::real likelihood_warp(
	const autodiff::VectorXreal& theta,
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	std::vector<IndividualParameters>& parameters
);

#endif // GRADEX_H