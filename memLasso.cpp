// C++ includes
#include <iostream>
#include <memory>

// autodiff include
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/real.hpp>
#include <autodiff/forward/real/eigen.hpp>
using namespace autodiff;

#define console std::cout

#include "examples.hpp"
#include "ParameterView.hpp"
#include "src/ValueHolder.hpp"


void add(
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	std::unordered_map<std::string, std::reference_wrapper<Eigen::VectorXd> >& data,
	const char* name,
	Eigen::MatrixXd &value
) {
	//data[name] = Eigen::VectorXd(value.cols());
	holder.emplace(name, std::make_unique<ConstantHolder<Eigen::MatrixXd>>(value));
	//data.emplace(name, holder.at(name)->view());
}

void add(
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	std::unordered_map<std::string, std::reference_wrapper<Eigen::VectorXd> >& data,
	const char* name,
	Eigen::VectorXd value,
	const std::vector<int>& mapping
) {
	//data[name] = Eigen::VectorXd(1);
	holder.emplace(name, std::make_unique<ConstantHolder<Eigen::VectorXd>>(value, mapping));
	//data.emplace(name, holder.at(name)->view());

}

VectorXreal m(
	const real& a,
	const real& b,
	const VectorXreal& ti
) {
	return a + (b * ti).array();
}


real likelihood(
	//const VectorXreal& beta,
	//const real& a,
	//const real& b,
	const VectorXreal& theta,
	//const VectorXreal& Xi,
	const Eigen::VectorXd& yi,
	const Eigen::VectorXd& ti
) {
	ParameterView<real> par(theta);
	real a = par.scalar();
	real b = par.scalar();

	VectorXreal yi_hat =  m(a,b,ti);
	VectorXreal diffi = yi - yi_hat;
	VectorXreal loss = diffi.array().pow(2);

	return loss.mean();
}

real likelihood_warp(
	const VectorXreal& theta,
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> &holder
	)
{
	const Eigen::VectorXd& yi = holder.at("y")->view();
	const Eigen::VectorXd& ti = holder.at("time")->view();

	return likelihood(theta, yi, ti);
}

int main() {
	//ad_example_1();
	//ad_example_2();
	ad_example_3();
	ad_example_4();

	Eigen::VectorXd buffer(3);
	buffer << 1.0, 2.0, 3.0;

	Eigen::Map<Eigen::VectorXd> mapped_vec(buffer.data(), buffer.size());
	print_vec("mapped_vec", mapped_vec);
	print_vec("buffer", buffer);

	buffer << 4.0, 5.0, 6.0;
	print_vec("mapped_vec", mapped_vec);
	print_vec("buffer", buffer);


	// ======================================================= //
	
	// Generate data
	Eigen::VectorXd y;
	Eigen::MatrixXd X;
	Eigen::VectorXd time;
	std::vector<int> J_mapping;
	std::vector<int> N_mapping;
	gen_data(y, J_mapping, N_mapping, X, time);

	//print_vec("y", y);
	//print_vec("X", X);
	//print_vec("time", time);



	VectorXreal beta(P);
	beta << 0, 0, 0;
	real a = 0.0;
	real b = 0.0;
	real value = 0.0;


	VectorXreal theta(2);
	theta << 0, 1;
	Eigen::VectorXd grad(2);
	Eigen::VectorXd cumgrad2(2);
	cumgrad2.setZero();
	Eigen::MatrixXd jacobian(N, theta.size());

	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> holder;
	std::unordered_map<std::string, std::reference_wrapper<Eigen::VectorXd>> data;

	add(holder, data, "X", X);
	add(holder, data, "y", y, N_mapping);
	add(holder, data, "time", time, N_mapping);

	
	int max_iter = 1000;
	for (int k = 0; k < max_iter; ++k) {
		//console << "\r" << (float)k / max_iter << std::flush;

		for (int i = 0; i < N ; i++) {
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
		console << "\r(" << float(k)/max_iter << ") precond = " 
			<< (adapted_lr.array() * grad.array()).matrix().transpose() 
			<< " grad = " << grad.transpose() << std::flush;
		

		double lr = 10.0;
		theta -= lr * (adapted_lr.array() * grad.array()).matrix();
	}

	console << std::endl;
	console << "likelihood = " << value << std::endl;
	console << "theta = " << theta.transpose() << std::endl;
	console << "Jac = \n" << jacobian << std::endl;
	
	return 0;

}