// C++ includes
#include <iostream>

// autodiff include
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/real.hpp>
#include <autodiff/forward/real/eigen.hpp>

#include "src/ValueHolder.hpp"
#include "ParameterView.hpp"

#define console std::cout


constexpr int P = 3;
constexpr int N = 3;
constexpr int J = 4;

void gen_data(
	Eigen::VectorXd& y,
	std::vector<int>& J_mapping,
	std::vector<int>& N_mapping,
	Eigen::MatrixXd& X,
	Eigen::VectorXd& time
) {


	time.resize(N * J);
	for (int i = 0; i < N; ++i) {
		for (int j = 0; j < J; ++j) {
			time(i * J + j) = static_cast<double>(j);
		}
	}
	Eigen::VectorXd a(1, 1);
	a << 1.2;

	X = Eigen::MatrixXd::Random(P, N);
	X.transposeInPlace();

	Eigen::VectorXd beta = Eigen::VectorXd::Random(P);
	beta << 0.5, 1, -1;

	Eigen::VectorXd b(1, 1);
	b << 3.6;



	y.resize(N * J);
	y.setZero();
	Eigen::VectorXd intercept = a(0, 0) + (X * beta).array();

	J_mapping.resize(N * J);
	N_mapping.resize(N * J);

	for (int i = 0; i < N; ++i) {
		for (int j = 0; j < J; ++j) {
			y(i * J + j) = intercept(i) + b(0, 0) * time(i * J + j);
			J_mapping[i * J + j] = i * J + j;
			N_mapping[i * J + j] = i;
		}
	}
}



void add(
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	const char* name,
	Eigen::MatrixXd& value
) {
	holder.emplace(name, std::make_unique<ConstantHolder<Eigen::MatrixXd>>(value));
}

void add(
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	const char* name,
	Eigen::VectorXd value,
	const std::vector<int>& mapping
) {
	holder.emplace(name, std::make_unique<ConstantHolder<Eigen::VectorXd>>(value, mapping));

}

autodiff::VectorXreal m(
	const autodiff::real& a,
	const autodiff::real& b,
	const autodiff::VectorXreal& ti
) {
	return a + (b * ti).array();
}


autodiff::real likelihood(
	//const VectorXreal& beta,
	//const real& a,
	//const real& b,
	const autodiff::VectorXreal& theta,
	//const VectorXreal& Xi,
	const Eigen::VectorXd& yi,
	const Eigen::VectorXd& ti
) {
	ParameterView<autodiff::real> par(theta);
	autodiff::real a = par.scalar();
	autodiff::real b = par.scalar();

	autodiff::VectorXreal yi_hat = m(a, b, ti);
	autodiff::VectorXreal diffi = yi - yi_hat;
	autodiff::VectorXreal loss = diffi.array().pow(2);

	return loss.mean();
}

autodiff::real likelihood_warp(
	const autodiff::VectorXreal& theta,
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder
)
{
	const Eigen::VectorXd& yi = holder.at("y")->view();
	const Eigen::VectorXd& ti = holder.at("time")->view();

	return likelihood(theta, yi, ti);
}


void example_gradient1() {

	Eigen::VectorXd y;
	Eigen::MatrixXd X;
	Eigen::VectorXd time;
	std::vector<int> J_mapping;
	std::vector<int> N_mapping;
	gen_data(y, J_mapping, N_mapping, X, time);

	autodiff::VectorXreal beta(P);
	beta << 0, 0, 0;
	autodiff::real a = 0.0;
	autodiff::real b = 0.0;
	autodiff::real value = 0.0;


	autodiff::VectorXreal theta(2);
	theta << 0, 1;
	Eigen::VectorXd grad(2);
	Eigen::VectorXd cumgrad2(2);
	cumgrad2.setZero();
	Eigen::MatrixXd jacobian(N, theta.size());

	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> holder;

	add(holder, "X", X);
	add(holder, "y", y, N_mapping);
	add(holder, "time", time, N_mapping);


	int max_iter = 100;
	for (int k = 0; k < max_iter; ++k) {
		//console << "\r" << (float)k / max_iter << std::flush;

		for (int i = 0; i < N; i++) {
			for (auto& pair : holder) {
				pair.second->next(i);
			}/*
			for (auto& pair : data) {
				console << pair.first << " = " << pair.second.transpose() << std::endl;;
			}*/
			//gradient(likelihood, wrt(theta), at(theta, y, time), value, grad);
			gradient(likelihood_warp, wrt(theta), at(theta, holder), value, grad);

			jacobian.row(i) = grad.transpose();
		}
		//console << "likelihood = " << value << std::endl;
		//console << "theta = " << theta.transpose() << std::endl;

		// Gradient descent update.
		//console << "jac.sum = " << jacobian.colwise().sum().transpose() << std::endl;
		grad = jacobian.colwise().sum();
		cumgrad2 += grad.array().pow(2).matrix();
		Eigen::VectorXd adapted_lr = 1 / (cumgrad2.array().sqrt() + 1e-8);

		//console << "theta = " << theta.transpose() << std::endl;
		//console << "grad = " << grad.transpose() << std::endl;
		console << "\r(" << float(k) / max_iter << ") precond = "
			<< (adapted_lr.array() * grad.array()).matrix().transpose()
			<< " grad = " << grad.transpose() << std::flush;


		double lr = 10.0;
		theta -= lr * (adapted_lr.array() * grad.array()).matrix();
	}

	console << std::endl;
	console << "likelihood = " << value << std::endl;
	console << "theta = " << theta.transpose() << std::endl;
	console << "Jac = \n" << jacobian << std::endl;

}