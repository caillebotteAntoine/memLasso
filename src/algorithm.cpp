#include "algorithm.hpp"
#include "Model.hpp"

void GradientDescent::Init()
{
	cumgrad2.resizeLike(_model->theta());
	cumgrad2.setZero();

	theta_mean = _model->theta();
	threshold = autodiff::VectorXreal::Constant(_model->theta().size(), 1e-3);

}


bool GradientDescent::BreakingRule(int k)
{
	autodiff::VectorXreal old_theta_mean = theta_mean;
	theta_mean = (old_theta_mean * k + _model->theta()) / (k + 1);
	auto breaking_rules = (theta_mean - old_theta_mean).cwiseAbs().array() < threshold.array();
	bool converged = breaking_rules.all();

	return k > 100 && converged;
}

void GradientDescent::Run()
{
	Init();
	_model->Log();

	console << "starting gradient descent !" << std::endl;
	int max_iter = 1000;
	for (int k = 0; k < max_iter; ++k) {
		_model->GibbsSamplerStep();
		_model->Compute();

		Eigen::VectorXd grad = _model->grad();
		cumgrad2 += grad.array().pow(2).matrix();
		Eigen::VectorXd adapted_lr = 1 / (cumgrad2.array().sqrt() + 1e-8);

		if (k % (max_iter / 10) == 0) {
			console << "(" << float(k) / max_iter << ")"
				<< "\n\t _model = " << _model->loss().sum()
				<< "\n\t grad = " << grad.transpose()
				<< "\n\t precond = " << (adapted_lr.array() * grad.array()).matrix().transpose()
				<< "\n\t theta = " << _model->theta().transpose() << std::endl;
		}

		double lr = 0.1;
		_model->UpdateTheta(lr * (adapted_lr.array() * grad.array()));
		_model->Log();

		if (BreakingRule(k)) {
			console << "Stopping at step " << k << " because of breaking rules" << std::endl;
			break;
		}
	}

	console << std::endl;
	_model->Compute();
	print("likelihood", _model->loss().sum());
	print("theta", _model->theta());
}

