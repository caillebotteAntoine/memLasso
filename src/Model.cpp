#include "Model.hpp"
#include "Sampler.hpp"

#include "ParameterView.hpp"
#include "IndividualParameters.hpp"

autodiff::real loglikelihood(
	const VectorXreal& theta,
	Node* root,
	const std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& data,
	std::map<std::string, ParameterPosition> &_parameter_map
)
{
	ParameterView<autodiff::real> par(theta, _parameter_map);
	autodiff::real var_residuals = par.scalar("var_residuals");

	const Eigen::VectorXd& yi = data.at("y")->view_on_i();

	autodiff::VectorXreal yi_hat = root->eval(data);
	autodiff::VectorXreal diffi = yi - yi_hat;
	autodiff::VectorXreal loss = diffi.array().pow(2) / var_residuals + log(2 * M_PI * var_residuals);

	return -0.5 * loss.sum();
}

VectorXreal Prior(
	const VectorXreal& theta,
	const Eigen::MatrixXd& x,
	std::map<std::string, ParameterPosition>& _parameter_map
)
{
	ParameterView<real> par(theta, _parameter_map);
	VectorXreal mean = par.vector("mean");
	MatrixXreal cov = par.cov("cov");

	return LogGaussianDensity(x, mean, cov);
}

Model::Model(
	autodiff::VectorXreal theta_0,
	Node* root,
	std::unordered_map<std::string, ConstantHolder>& data,
	std::map<std::string, Eigen::VectorXd>& individuals_parameters,
	std::map<std::string, ParameterPosition>& parameter_map,
	std::vector<std::vector<int>>& mapping
) :
	_N(mapping.size()),
	_D(0),
	_root(root),
	_theta(theta_0),
	_parameter_map(parameter_map),
	_grad(theta_0.size())

{
	// copy ConstantHolder to the model's data map
	for (const auto& pair : data) {
		this->data.emplace(
			pair.first, 
			std::make_unique<ConstantHolder>(pair.second)
		);
		console << pair.first << " emplaced in models !" << std::endl;
	}
	
	// create the individual parameters matrix
	_D = individuals_parameters.size();
	std::vector<SamplerConfig> sampler_configs(_D);
	
	_sampler.Init(_N, individuals_parameters, sampler_configs, this);
	console << "Sampler initiated in models !" << std::endl;
	// create individual parameters to the model's data map
	size_t k = 0;
	for (auto pair : individuals_parameters) {

		this->data.emplace(
			pair.first,
			std::make_unique<IndividualParameters>(
				_sampler.GetIndividualParametersData(k),
				mapping
			)
		);
		k++;
		console << pair.first << " emplaced in models !" << std::endl;
	}
	
	logger_theta.open("log_theta.csv", _theta.size());
	console << "Theta logger initiated in models !" << std::endl;
	
	_grad.setZero();
	logger_grad.open("log_grad.csv", _grad.size());
	console << "Grad logger initiated in models !" << std::endl;
}

void Model::GibbsSamplerStep()
{
	_sampler.Step();
}

void Model::Compute()
{
	if (is_updated)
		return;

	real loss_i;

	autodiff::jacobian(
		Prior,
		autodiff::wrt(_theta),
		autodiff::at(
			_theta,
			_sampler.GetIndividualParameters(),
			_parameter_map
		),
		_loss,
		_jac
	);

	_grad = _jac.colwise().sum();
	//print("jac prior", _grad);

	for (size_t i = 0; i < _N; i++) {
		for (auto& pair : data) {
			pair.second->next(i);
		}
		gradient(
			loglikelihood,
			wrt(_theta),
			at(_theta, _root, data, _parameter_map),
			loss_i,
			_grad
		);
		_jac.row(i) += _grad.transpose();
		_loss(i) += loss_i;
	}

	_grad = _jac.colwise().sum();
	//print("jac", _grad);
	is_updated = true;


	if (isinf(_loss))
	{
		throw std::runtime_error("Loss is infinite! Check your model and data or initialization values");
	}
	if (isnan(_loss))
	{
		throw std::runtime_error("Loss is NaN! Check your model and data or initialization values");
	}
	//if (Eigen::isinf(_grad.array()).any())
	//{
	//	console << "Gradient is infinite! Check your model and data or initialization values" << std::endl;
	//}
	//if (Eigen::isnan(_grad.array()).any())
	//{
	//	console << "Gradient is NaN! Check your model and data or initialization values" << std::endl;
	//}



}
