#pragma once
#ifndef SAMPLER_H
#define SAMPLER_H

#include <map>
#include "utils.hpp"
#include "CSVLogger.hpp"

class Model;


struct SamplerConfig {

	double proposal_sd = 1.0;
	int n_acceptance = 0;
	int iterations_done = 0;
	int adaptation_interval = 5;
	int data_size = 1;

	void AdaptProposalDistrib();
};;

class Sampler {
public:

	Sampler() {};
	
	void Init(
		Eigen::Index N,
		std::map<std::string, Eigen::VectorXd>& init_values,
		std::vector<SamplerConfig> configs,
		Model* model
	);

	double* GetIndividualParametersData(Eigen::Index k) {
		assert(k < ind_parameters.cols());
		return ind_parameters.col(k).data();
	}

	const Eigen::MatrixXd& GetIndividualParameters() const {
		return ind_parameters;
	}

	void Step();

	void Log() {

		for (size_t k = 0; k < _loggers.size(); k++) {
			Eigen::VectorXd data(ind_parameters.rows() + 1);
			data(0) = configs[k].proposal_sd;
			data.tail(ind_parameters.rows()) = ind_parameters.col(k);

			_loggers[k].log_buffered(data);
		}
	}

private:
	void Propose(size_t k);
	void Accept(size_t k, const Eigen::VectorXd& xk);
	void AdaptProposalDistrib();

	Eigen::MatrixXd ind_parameters;
	std::vector<SamplerConfig> configs;
	Model* _model = nullptr;

	std::vector<CSVLogger<Eigen::VectorXd>> _loggers;


};

// https://en.wikipedia.org/wiki/Multivariate_normal_distribution
autodiff::VectorXreal LogGaussianDensity(
	const Eigen::MatrixXd& x,
	const autodiff::VectorXreal& mean,
	const autodiff::MatrixXreal& cov
);
#endif // SAMPLER_H
