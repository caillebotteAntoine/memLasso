

#include "utils.hpp"


class Model;


class GradientDescent {
public:
	GradientDescent(Model* model) : _model(model) {};

	void Run();
	void Init();

private:
	Model* _model;

	Eigen::VectorXd cumgrad2;
	autodiff::VectorXreal theta_mean, threshold;

	bool BreakingRule(int k);


};