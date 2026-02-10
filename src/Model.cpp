
#include "Model.hpp"


#include "ParameterView.hpp"
#include "IndividualParameters.hpp"





VectorXreal Prior(
	const VectorXreal& theta,
	const std::vector<IndividualParameters>& ind_parameters
)
{
	size_t D = ind_parameters.size();
	size_t N = ind_parameters.begin()->length();

	ParameterView<real> par(theta);
	VectorXreal mean = par.vector(D);
	MatrixXreal cov = par.cov(D);

	Eigen::MatrixXd x(N, D); // shape = (N,D)
	for (size_t i = 0; i < D; ++i) {
		x.col(i) = ind_parameters[i].get_value(); // shape = (N,1)
	}

	return LogGaussianDensity(x, mean, cov);
}



void Model::Simulate()
{
	for (auto& para : ind_parameters) {
		para.simulate();

	}
}

void Model::Compute()
{
	if (is_updated)
		return;

	real loss_i;

	/*_loss.resize(N);
	_jac.resize(N, _theta.size());
	_loss.setZero();
	_jac.setZero();*/

	autodiff::jacobian(
		Prior,
		autodiff::wrt(_theta),
		autodiff::at(_theta, ind_parameters),
		_loss,
		_jac
	);

	for (int i = 0; i < N; i++) {
		for (auto& pair : data) {
			pair.second->next(i);
		}
		for (auto& para : ind_parameters) {
			para.next(i);
		}
		gradient(
			likelihood_warp,
			wrt(_theta),
			at(_theta, data, ind_parameters),
			loss_i,
			_grad
		);
		_jac.row(i) += _grad.transpose();
		_loss(i) += loss_i;
	}

	_grad = _jac.colwise().sum();
	is_updated = true;
}


void Model::AddData(
	const char* name,
	Eigen::MatrixXd& value
) {
	data.emplace(name, std::make_unique<ConstantHolder<Eigen::MatrixXd>>(value));
}

void Model::AddData(
	const char* name,
	Eigen::VectorXd value,
	const std::vector<int>& mapping
) {
	data.emplace(name, std::make_unique<ConstantHolder<Eigen::VectorXd>>(value, mapping));
}

void Model::add_individual_parameter(
	double x,
	std::vector<std::vector<int>> mapping
) {
	ind_parameters.emplace_back(IndividualParameters(this, 1.0, mapping));
}