#include "individualParameters.hpp"

using autodiff::VectorXreal;
using autodiff::real;
using autodiff::MatrixXreal;

IndividualParameters::IndividualParameters(
	double x,
	std::vector<std::vector<int>> individual_mapping
):
	value(Eigen::VectorXd::Constant(individual_mapping.size(), x))
{
	data.resize(0);

	for (size_t i = 0; i < individual_mapping.size(); ++i) {
		size_t ni = individual_mapping[i].size();
		sizes.push_back(ni);
		data.push_back(Eigen::VectorXd(ni).setConstant(x));
		std::cout << "data[" << i << "] (size = " << sizes.back() << ") = " << data.back().transpose() << std::endl;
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
		logdet += log(L(i, i));

	return autodiff::real(2) * logdet;
}

VectorXreal LogGaussianDensity(
	std::vector<IndividualParameters>& parameters,
	const VectorXreal& mean,
	const MatrixXreal& L
) {
	size_t N = parameters.begin()->length();
	size_t D = mean.size();

	Eigen::MatrixXd x(N, D); // shape = (N,D)
	for (size_t i = 0; i < parameters.size(); ++i) {
		x.col(i) = parameters[i].get_value(); // shape = (N,1)
	}

	MatrixXreal diff = x.rowwise() - mean.transpose(); // shape = (N,D)
	//print("x - mean", diff);

	// cov = L * L^T => cov^-1 = (L^T)^-1 * L^-1
	// (x - mean)^T * cov^-1 * (x - mean)
	// = (x - mean)^T * (L^T)^-1 * L^-1 * (x - mean)
	// = ||L^-1 * (x - mean)^T||^2
	// shape = (N,D).T * (D, D) * (N, D) = (N, D) * (N, D) = (N, D)
	// solve : L * y = diff^T => y = L^-1 * diff^T
	MatrixXreal L_inv_diff_T = L.template triangularView<Eigen::Lower>().solve(diff.transpose()); // shape = (D, N)
	//print("L^-1 * (x - mean)^T", L_inv_diff_T);


	auto quadratic_form = L_inv_diff_T.array() * L_inv_diff_T.array(); // shape = (D, N)
	//print("quadratic_form", quadratic_form);
	auto quadratic_form_by_N = quadratic_form.colwise().sum(); // shape = (N, 1)

	real log_det_cov = logdet(L);
	//print("log_det_cov", log_det_cov);
	autodiff::real constant_term = D * log(2 * M_PI) + log_det_cov;

	auto log_density = -0.5 * (constant_term + quadratic_form_by_N.array()); //  shape = (N, 1)
	//print("log_density", log_density);

	return log_density;
}