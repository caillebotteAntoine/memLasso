#include "Sampler.hpp"
#include "Model.hpp"
#include <Eigen/Cholesky> 


autodiff::real logdet(const Eigen::Matrix<autodiff::real, Eigen::Dynamic, Eigen::Dynamic>& L)
{
	// Standard Cholesky decomposition : X = LL^T, where L is lower triangular
	// det(X) = det(L) * det(L^T) = (det(L))^2, and log(det(X)) = 2 * log(det(L))
	autodiff::real logdet = 0;
	for (int i = 0; i < L.rows(); ++i)
		logdet += autodiff::detail::log(autodiff::detail::abs(L(i, i)));

	return autodiff::real(2) * logdet;
}


VectorXreal LogGaussianDensity(
	const Eigen::MatrixXd& x,
	const VectorXreal& mean,
	const MatrixXreal& cov
) {
	size_t D = x.cols();
	MatrixXreal diff = x.rowwise() - mean.transpose(); // shape = (N,D)
	#ifdef DEBUG
		//print("x - mean", diff);
	#endif // DEBUG

	Eigen::LLT<MatrixXreal> llt(cov);
	if (llt.info() != Eigen::Success) {
		throw std::runtime_error("Cholesky decomposition of the covariance matrix failed. The matrix might not be positive definite.");
	}

	// cov = L * L^T => cov^-1 = (L^T)^-1 * L^-1
	// (x - mean)^T * cov^-1 * (x - mean)
	// = (x - mean)^T * (L^T)^-1 * L^-1 * (x - mean)
	// = ||L^-1 * (x - mean)^T||^2
	// shape = (N,D).T * (D, D) * (N, D) = (N, D) * (N, D) = (N, D)
	// solve : L * y = diff^T => y = L^-1 * diff^T
	MatrixXreal cov_inv_diff_T = llt.solve(diff.transpose()); // shape = (D, N)
	//print("cov^-1 * (x - mean)^T", cov_inv_diff_T);
	MatrixXreal tmp = cov * cov_inv_diff_T; // shape = (D, D) * (D, N) = (D, N)
	//print("L * L^-1 * (x - mean)^T", tmp);

	MatrixXreal quadratic_form = cov_inv_diff_T.array().transpose() * diff.array(); // shape = (N,D)
	//print("quadratic_form", quadratic_form);
	VectorXreal quadratic_form_by_N = quadratic_form.rowwise().sum(); // shape = (N, 1)
	//print("quadratic_form_by_N", quadratic_form_by_N);

	real log_det_cov = logdet(llt.matrixL());
	//print("log_det_cov", log_det_cov);
	real constant_term = D * log(2 * M_PI) + log_det_cov;
	//print("constant_term", constant_term);

	VectorXreal log_density = -0.5 * (constant_term + quadratic_form_by_N.array()); //  shape = (N, 1)
	//print("log_density", log_density);

	return log_density;
}





void Sampler::Init(
	Eigen::Index N,
	std::map<std::string, Eigen::VectorXd>& init_values,
	std::vector<SamplerConfig> configs,
	Model* model
) {
	assert(configs.size() == init_values.size());

	this->ind_parameters = Eigen::MatrixXd(N, configs.size());
	_loggers.reserve(configs.size());
	this->configs = configs;

	size_t k = 0;
	for (auto pair : init_values) {
		console << "Initializing individual parameters for " << pair.first << std::endl;
		this->configs[k].data_size = N;

		Eigen::VectorXd x = this->ind_parameters.col(k);
		console << "this->ind_parameters.col(k)" << x.size() << std::endl;
		console << "pair.second" << pair.second.size() << std::endl;
		//this->ind_parameters.col(k) = pair.second;
		_loggers.push_back(CSVLogger<Eigen::VectorXd>());
		//_loggers[k].open("log_ind_param_" + std::to_string(k) + ".csv", N+1);
		k++;
	}

	this->_model = model;
};

void Sampler::Step()
{
	Eigen::Index N = ind_parameters.rows();
	for (Eigen::Index k = 0; k < ind_parameters.cols(); k++) 
	{
		Eigen::VectorXd current_data = ind_parameters.col(k);
		_model->Compute();
		auto current_score = _model->loss();

		Propose(k);
		_model->Compute();
		auto proposal_score = _model->loss();

		Eigen::VectorXd log_u = RandomGenerator::Uniform(N, 0.0, 1.0).array().log();
		auto acceptance_mask = (proposal_score - current_score).array() > log_u.array();

		const Eigen::VectorXd& proposed_data = ind_parameters.col(k);
		Accept(k, acceptance_mask.select(proposed_data, current_data));

		configs[k].iterations_done++;
		configs[k].n_acceptance += acceptance_mask.cast<int>().sum();
	}

	AdaptProposalDistrib();
}

void Sampler::Accept(size_t i, const Eigen::VectorXd& xi) {
	ind_parameters.col(i) = xi;
	_model->HaveToBeUpdated();
}

void Sampler::Propose(size_t i) {
	ind_parameters.col(i) += RandomGenerator::Gaussian(
		ind_parameters.rows(), 
		0.0, 
		configs[i].proposal_sd
	);

	_model->HaveToBeUpdated();
}

void SamplerConfig::AdaptProposalDistrib()
{
	if (iterations_done % adaptation_interval == 0)
	{
		double acceptance_rate = static_cast<double>(n_acceptance) / (data_size * adaptation_interval);
		double log_sd = std::log(proposal_sd);
		log_sd += 0.05 * (acceptance_rate - 0.4);
		proposal_sd = std::exp(log_sd);
		//c.proposal_sd = std::max(0.1, std::min(10.0, c.proposal_sd)); 

		//console
		//	<< "Adapted proposal_sd = " << proposal_sd 
		//	<< " (acceptance_rate = " << acceptance_rate << ")" 
		//	<< std::endl;

		n_acceptance = 0;
		iterations_done = 0;
	}
}

void Sampler::AdaptProposalDistrib()
{
	for (size_t k = 0 ; k < configs.size() ; k++){
		configs[k].AdaptProposalDistrib();
	}
}