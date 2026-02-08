#include "individualParameters.hpp"
	

using autodiff::VectorXreal;
using autodiff::real;
using autodiff::MatrixXreal;

IndividualParameters::IndividualParameters(
	double x,
	std::vector<std::vector<int>> individual_mapping
):
	value(RandomGenerator::Gaussian(individual_mapping.size(), x, x))
	//value(Eigen::VectorXd::Constant(individual_mapping.size(), x))
{
	data.resize(0);
	console << "mean = " << value.mean() << ", var = " << value.array().square().mean() - std::pow(value.mean(), 2) << std::endl;

	for (size_t i = 0; i < individual_mapping.size(); ++i) {
		size_t ni = individual_mapping[i].size();
		sizes.push_back(ni);
		data.push_back(Eigen::VectorXd(ni).setConstant(value[i]));
		//std::cout << "data[" << i << "] (size = " << sizes.back() << ") = " << data.back().transpose() << std::endl;
	}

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
	std::vector<IndividualParameters>& parameters,
	const VectorXreal& mean,
	const MatrixXreal& cov
) {
	size_t N = parameters.begin()->length();
	size_t D = mean.size();

	Eigen::MatrixXd x(N, D); // shape = (N,D)
	for (size_t i = 0; i < parameters.size(); ++i) {
		x.col(i) = parameters[i].get_value(); // shape = (N,1)
	}

	MatrixXreal diff = x.rowwise() - mean.transpose(); // shape = (N,D)
	//print("x - mean", diff);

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