// C++ includes
#include <memory>
#include "src/utils.hpp"

using namespace autodiff;

#include "src/examples.hpp"
#include "src/grad_examples.hpp"
#include "src/ParameterView.hpp"
#include "src/ValueHolder.hpp"

#include "src/IndividualParameters.hpp"

template<typename Fun>
void GD(
	const Fun& loss,
	VectorXreal& theta,
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	std::vector<IndividualParameters>& parameters
)
{
	autodiff::real value = 0.0;
	Eigen::VectorXd grad(theta.size());
	Eigen::VectorXd cumgrad2(theta.size());	
	Eigen::MatrixXd jac;
	grad.setZero();
	cumgrad2.setZero();

	VectorXreal prior_v;
	Eigen::MatrixXd prior_jac;


	console << "starting gradient descent !" << std::endl;
	int max_iter = 200;
	for (int k = 0; k < max_iter; ++k) {

		jacobian(loss, wrt(theta), at(theta, holder, parameters), prior_v, prior_jac);

		grad.setZero();
		jac = prior_jac;
		//print("jac", jac);
		for (int i = 0; i < N; i++) {
			for (auto& pair : holder) {
				pair.second->next(i);
			}
			
			jac.row(i) += grad.transpose();
		}
		//print("jac", jac);

		// Gradient descent update.
		grad = jac.colwise().sum();
		cumgrad2 += grad.array().pow(2).matrix();
		Eigen::VectorXd adapted_lr = 1 / (cumgrad2.array().sqrt() + 1e-8);

		console << "(" << float(k) / max_iter << ")"
			<< "\n\t grad = " << grad.transpose() 
			<< "\n\t precond = " << (adapted_lr.array() * grad.array()).matrix().transpose()
			<< "\n\t theta = " << theta.transpose() << std::endl;


		double lr = 1.0;
		theta += lr * (adapted_lr.array() * grad.array()).matrix();
	}

	console << std::endl;
	console << "likelihood = " << value << std::endl;
	print("theta", theta);
	print("jac", jac);
	grad = jac.colwise().sum();
	print("jac.colwise().sum()", grad );
}


VectorXreal gaussian_test(
	const VectorXreal& theta,
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	std::vector<IndividualParameters>& parameters
)
{
	ParameterView<real> par(theta);
	VectorXreal mean = par.vector(2);
	MatrixXreal cov = par.cov(2);

	auto out = LogGaussianDensity(
		parameters,
		mean,
		cov
	);

	return out;
}

int main() {
	//ad_example_1();
	//ad_example_2();
	//ad_example_3();
	//ad_example_4();
	//ad_example_5();
	//eigen_map_buffer();
	//example_gradient1();


	/*
	autodiff::MatrixXreal a(4,4);
	a << 9, 3, 1, 5, 3, 7, 5, 1, 1, 5, 9, 2, 5, 1, 2, 6;
	autodiff::MatrixXreal L = a.llt().matrixL();
	print("L", L);
	//Array([[ 3., 1., 0.33333333, 1.66666667],
	//		 [0., 2.44948974, 1.90515869, -0.27216553],
	//		 [0., 0., 2.29330749, 0.8559528],
	//		 [0., 0., 0., 1.55418563]], dtype = float64)
	console << logdet(L) << std::endl;
	//6.53087763

	autodiff::MatrixXreal b(2, 4);
	b << 1, 2, 3, 4, 5, 6, 7, 8;
	print("b", b);

	autodiff::MatrixXreal L_inv_b_T = L.template triangularView<Eigen::Lower>().solve(b.transpose());
	autodiff::MatrixXreal c = L.transpose() * L_inv_b_T;
	print("L_inv_b_T",c);

	


	// ======================================================= //
	Eigen::MatrixXd A(2,2), b(2,2);
	A << 2, -1, -1, 3;
	b << 1, 2, 3, 1;
	Eigen::LLT<Eigen::MatrixXd> llt(A);

	std::cout << "Here is the matrix A:\n" << A << std::endl;
	std::cout << "Here is the right hand side b:\n" << b << std::endl;
	std::cout << "Computing LLT decomposition..." << std::endl;
	llt.compute(A);
	std::cout << "The solution is:\n" << llt.solve(b) << std::endl;
	A(1, 1)++;
	std::cout << "The matrix A is now:\n" << A << std::endl;
	std::cout << "Computing LLT decomposition..." << std::endl;
	llt.compute(A);
	std::cout << "The solution is now:\n" << llt.solve(b) << std::endl;
	std::cout << "The solution is now:\n" << A * llt.solve(b) << std::endl;*/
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

	// ====================================================== //
	auto index = build_index_by_id(N_mapping);
	std::vector<IndividualParameters> parameters;
	parameters.push_back(IndividualParameters(1.0, index));
	parameters.push_back(IndividualParameters(2.0, index));

	// ====================================================== //

	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> holder;

	add(holder, "X", X);
	add(holder, "y", y, N_mapping);
	add(holder, "time", time, N_mapping);

	autodiff::VectorXreal theta(2+3);
	theta << 0, 0, 1, 1, 0.0;

	//autodiff::VectorXreal value;
	//Eigen::VectorXd grad(theta.size());
	////print("grad", grad);
	//Eigen::MatrixXd J(theta.size(), theta.size());

	//value = gaussian_test(theta, holder, parameters);
	//print("value", value);

	//jacobian(gaussian_test, wrt(theta), at(theta, holder, parameters), value, J);
	//print("value", value);
	//print("J", J);

	//console << std::endl;
	// ====================================================== //
	GD(gaussian_test, theta, holder, parameters);

	ParameterView<real> par(theta);
	VectorXreal mean = par.vector(2);
	MatrixXreal cov = par.cov(2);
	print("mean", mean);
	print("cov", cov);


	return 0;

}