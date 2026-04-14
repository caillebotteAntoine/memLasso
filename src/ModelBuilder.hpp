#pragma once
#ifndef BUILDER_H
#define BUILDER_H

#include "utils.hpp"

#include "Model.hpp"
#include "ParameterView.hpp"

class ValueHolder;



class ModelBuilder {
public:

	ModelBuilder(std::vector<std::vector<int>>& mapping) : _mapping(mapping), offset(0) {};
	~ModelBuilder() {};

	void AddData(const std::string name, Eigen::MatrixXd& x);
	void AddData(const std::string name, Eigen::VectorXd& x);
	void AddIndividualParameter(const std::string name, Eigen::VectorXd& x);

	void AddParameter(ParameterType type, std::string name, size_t nrow, size_t ncol = 0);

	Model* Build(autodiff::VectorXreal theta_0, Node* root);

	void CheckParameterMap(const autodiff::VectorXreal& theta) const;

	Eigen::VectorXd InitializeTheta() {
		return ::InitializeTheta<double>(_parameter_map);
	}

private:
	std::vector<std::vector<int>> _mapping;

	std::unordered_map<std::string, ConstantHolder> data;
	std::map<std::string, Eigen::VectorXd> individuals_parameters;
	std::map<std::string, ParameterPosition> _parameter_map;
	size_t offset;


};


#endif // BUILDER_H
