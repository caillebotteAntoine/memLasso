#pragma once
#ifndef MODEL_H
#define MODEL_H

#include "utils.hpp"

#include "CSVLogger.hpp"

#include "Sampler.hpp"
#include "ast.hpp"
#include "ParameterView.hpp"

class IndividualParameters;
class ValueHolder;
class Sampler;


class Model {

public:
	Model(autodiff::VectorXreal theta_0, Node* root, size_t N) :
		_N(N),
		_D(0),
		_root(root),
		_theta(theta_0)
	{
	};

	Model(
		autodiff::VectorXreal theta_0, 
		Node* root,
		std::unordered_map<std::string, ConstantHolder>& data,
		std::map<std::string, Eigen::VectorXd>& individuals_parameters,
		std::map<std::string, ParameterPosition>& parameter_map,
		std::vector<std::vector<int>>& mapping
	);

	~Model() {};

	void GibbsSamplerStep();

	//log P(theta | data) = log P(theta) + log P(data | theta)
	//							|          |
	//					   _loss(i) + loss_i
	void Compute();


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
	void UpdateTheta(const Eigen::VectorXd& update)
	{
		_theta += update; 
		is_updated = false;
	}
	void HaveToBeUpdated() { is_updated = false; }

	void Log() {
		logger_theta.log_buffered(_theta);
		logger_grad.log_buffered(_grad);
		_sampler.Log();
	}

private:
	size_t _N, _D;
	Node* _root = nullptr;

	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> data;

	bool is_updated = false;

	autodiff::VectorXreal _theta;
	std::map<std::string, ParameterPosition> _parameter_map;
	CSVLogger<autodiff::VectorXreal> logger_theta;

	Eigen::MatrixXd _jac;
	autodiff::VectorXreal _loss;
	Eigen::VectorXd _grad;
	CSVLogger<Eigen::VectorXd> logger_grad;

	Sampler _sampler;



};

#endif // MODEL_H
