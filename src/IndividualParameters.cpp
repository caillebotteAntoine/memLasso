#include "IndividualParameters.hpp"
#include "Model.hpp"
#include <Eigen/Cholesky> 

using autodiff::VectorXreal;
using autodiff::real;
using autodiff::MatrixXreal;

size_t IndividualParameters::total_id = 0;

IndividualParameters::IndividualParameters(
	Model* model,
	double x,
	std::vector<std::vector<int>> individual_mapping
) :
	value(RandomGenerator::Gaussian(individual_mapping.size(), x, x)),
	n_acceptance(0),
	proposal_sd(10.0),
	_model(model),
	id(total_id++)
{
	data.resize(0);
	console << "mean = " << value.mean() << ", var = " << value.array().square().mean() - std::pow(value.mean(), 2) << std::endl;

	for (size_t i = 0; i < individual_mapping.size(); ++i) {
		size_t ni = individual_mapping[i].size();
		sizes.push_back(ni);
		data.push_back(Eigen::VectorXd(ni).setConstant(value[i]));
		//std::cout << "data[" << i << "] (size = " << sizes.back() << ") = " << data.back().transpose() << std::endl;
	}

	logger.open("ind_param_" + std::to_string(id) + ".csv", individual_mapping.size());
	logger.log(value);

	next(0);
}

void IndividualParameters::next(const int i) {
	assert(i >= 0 && i < sizes.size());
	buffer = Eigen::VectorXd::Constant(sizes[i], value[i]);
}

autodiff::real logdet(const Eigen::Matrix<autodiff::real, Eigen::Dynamic, Eigen::Dynamic>& L)
{
	// Standard Cholesky decomposition : X = LL^T, where L is lower triangular
	// det(X) = det(L) * det(L^T) = (det(L))^2, and log(det(X)) = 2 * log(det(L))
	//
	/*Eigen::LLT<Eigen::Matrix<autodiff::real, Eigen::Dynamic, Eigen::Dynamic>> llt(X);
	if (llt.info() != Eigen::Success) {
		throw std::runtime_error("Cholesky decomposition of the covariance matrix failed. The matrix might not be positive definite.");
	}*/
	//const auto& L = llt.matrixL();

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

void IndividualParameters::propose() {
	value += RandomGenerator::Gaussian(value.size(), 0.0, proposal_sd);
	_model->have_to_be_updated();
}
void IndividualParameters::set_value(const Eigen::VectorXd &x) {
	value = x;
	_model->have_to_be_updated();
}

void IndividualParameters::simulate()
{
	int N = value.size();
	Eigen::VectorXd current_data = value;
	_model->Compute();
	auto current_score = _model->loss();

	//print("current", value);
	propose();
	//print("proposal", value);

	_model->Compute();
	auto proposal_score = _model->loss();

	Eigen::VectorXd log_u = RandomGenerator::Uniform(N, 0.0, 1.0).array().log();
	auto acceptance_mask = (proposal_score - current_score).array() > log_u.array();
	set_value(acceptance_mask.select(value, current_data));

	//console << "current_score = " << current_score.transpose() << std::endl;
	//console << "proposal_score = " << proposal_score.transpose() << std::endl;
	//console << "n_acceptance" << n_acceptance << std::endl;
	logger.log(value);

	n_acceptance += acceptance_mask.cast<int>().sum();
	n_iterations++;
	adapt_proposal_variance();

}

void IndividualParameters::adapt_proposal_variance()
{
	//if (n_iterations == 0 || n_iterations % adaptation_interval != 0) {
		//return;
	//}

	double acceptance_rate = static_cast<double>(n_acceptance) / n_iterations;

	double log_sd = std::log(proposal_sd);
	log_sd += 0.05 * (acceptance_rate - 0.4);

	proposal_sd = std::exp(log_sd);
	proposal_sd = std::max(0.1, std::min(10.0, proposal_sd));

	//console << "Adapted proposal_sd = " << proposal_sd << " (acceptance_rate = " << acceptance_rate << ")" << std::endl;


	//n_acceptance = 0;
}