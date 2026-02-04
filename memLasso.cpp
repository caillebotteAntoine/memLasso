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
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> holder
	)
{
	const Eigen::VectorXd& yi = holder.at("y")->view();
	const Eigen::VectorXd& ti = holder.at("time")->view();

	return likelihood(theta, yi, ti);
}

int main() {
	ad_example_1();
	ad_example_2();
	ad_example_3();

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
	Eigen::VectorXd grad;
	Eigen::MatrixXd jacobian(N, theta.size());

	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> holder;
	std::unordered_map<std::string, std::reference_wrapper<Eigen::VectorXd>> data;

	add(holder, data, "X", X);
	add(holder, data, "y", y, N_mapping);
	add(holder, data, "time", time, N_mapping);

	

	for (int k = 0; k < 1000; ++k) {
		for (int i = 0; i < N ; i++) {
			for (auto& pair : holder) {
				pair.second->next(i);
			}/*
			for (auto& pair : data) {
				console << pair.first << " = " << pair.second.transpose() << std::endl;;
			}*/
			gradient(likelihood, wrt(theta), at(theta, y, time), value, grad);

			jacobian.row(i) = grad.transpose();
		}

		// Gradient descent update.
		//console << "jac.sum = " << jacobian.colwise().sum().transpose() << std::endl;
		double lr = 0.01;
		theta -= lr * jacobian.colwise().sum();
	}

	console << "likelihood = " << value << std::endl;
	console << "theta = " << theta.transpose() << std::endl;
	console << "Jac = \n" << jacobian << std::endl;
	
	/*
	

	// AD constants

	std::unordered_map<std::string, ConstantHolder> data;
	data.emplace("Xi", ConstantHolder(X, N_mapping));
	data.emplace("yi", ConstantHolder(y, J_mapping));
	data.emplace("ti", ConstantHolder(time, J_mapping));

	
	// AD Variables
	std::unordered_map<std::string, VariableHolder<ad::scl>> scl_params;
	std::unordered_map<std::string, VariableHolder<ad::mat>> mat_params;
	double* theta_data = theta.data();
	double* grad_data = grad.data();
	int offset = 0;

	scl_params.emplace("a", VariableHolder<ad::scl>(theta_data + offset, grad_data + offset));
	offset++;
	scl_params.emplace("b", VariableHolder<ad::scl>(theta_data + offset, grad_data + offset));
	offset++;
	mat_params.emplace("beta", VariableHolder<ad::mat>(theta_data + offset, grad_data + offset, P));

	//ad::VarView<double, ad::scl> p_a(theta.data(), grad.data());
	//ad::VarView<double, ad::scl> p_b(theta.data() + 1, grad.data() + 1);
	//ad::VarView<double, ad::mat> p_beta(theta.data() + 2, grad.data() + 2, P, 1);
	
	
	// Expression
	auto yi_hat = scl_params.at("a").v() + ad::dot(data.at("Xi").v(), mat_params.at("beta").v()) + scl_params.at("b").v() * data.at("ti").v();
	auto diffi = data.at("yi").v() - yi_hat;
	auto norm2i = ad::pow<2>(diffi);
	auto loss_expr = ad::bind(norm2i / (N * J));

	// Seed
	Eigen::MatrixXd seed(1, 1);
	seed.setOnes();

	double likelihood = 0.0;
	for (int k = 0; k < 10; ++k) {
		// Reset adjoint to zero before each gradient calculation.
		grad.setZero();
		likelihood = 0.0;

		// Loop over subjects.
		for (int i = 0; i < N*J; ++i) {
			for (auto& pair : data) {
				pair.second.next(i);
			}

			auto f = ad::autodiff(loss_expr, seed.array());
			likelihood += f.coeff(0);
			
			
		}

		// Gradient descent update.
		double lr = 0.01;
		theta -= lr * grad;
	}

	console << "likelihood = " << likelihood << std::endl;
	print_vec("theta", theta);
	print_vec("grad", grad);*/

	return 0;






}