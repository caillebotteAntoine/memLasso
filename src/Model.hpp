// likelihood.hpp
#pragma once
#ifndef LIKELIHOOD_H
#define LIKELIHOOD_H

#include "utils.hpp"
#include "grad_examples.hpp"


class IndividualParameters;
class ValueHolder;


class Model {

public:
	Model(autodiff::VectorXreal theta_0) : _theta(theta_0) {};
	~Model() {};

	void Simulate();

	//log P(theta | data) = log P(theta) + log P(data | theta)
	//							|          |
	//					   _loss(i) + loss_i
	void Compute();


	void AddData(const char* name, Eigen::MatrixXd& value);

	void AddData(
		const char* name,
		Eigen::VectorXd value,
		const std::vector<int>& mapping
	);

	void add_individual_parameter(
		double x,
		std::vector<std::vector<int>> mapping
	);


	auto jac() const {
		if (is_updated)
			return _jac;
		throw std::runtime_error("Jacobian not updated yet. Call Compute() before accessing the Jacobian.");

	}
	auto loss() const {
		if (is_updated)
			return _loss;
		throw std::runtime_error("Loss not updated yet. Call Compute() before accessing the loss.");
	}

	auto grad() const {
		if (is_updated)
			return _grad;
		throw std::runtime_error("Gradient not updated yet. Call Compute() before accessing the gradient.");
	}

	auto theta() const { return _theta; }
	void update_theta(const Eigen::VectorXd& update)
	{
		_theta += update; 
		is_updated = false;
	}
	void have_to_be_updated() { is_updated = false; }


private:
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> data;
	std::vector<IndividualParameters> ind_parameters;

	bool is_updated = false;

	autodiff::VectorXreal _theta;
	Eigen::MatrixXd _jac;
	autodiff::VectorXreal _loss;
	Eigen::VectorXd _grad;



};







#endif // LIKELIHOOD_H

