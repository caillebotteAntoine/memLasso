// C++ includes
#include <memory>
#include "src/utils.hpp"

using namespace autodiff;

#include "src/examples.hpp"
#include "src/grad_examples.hpp"
#include "src/ParameterView.hpp"

#include "src/IndividualParameters.hpp"

#include "src/Model.hpp"


void GD(
	Model& loss
)
{
	Eigen::VectorXd cumgrad2(loss.theta().size());
	cumgrad2.setZero();

	console << "starting gradient descent !" << std::endl;
	int max_iter = 1000;
	for (int k = 0; k < max_iter; ++k) {
		loss.Simulate();
		loss.Compute();

		//print("grad", loss.grad());

		Eigen::VectorXd grad = loss.grad();
		cumgrad2 += grad.array().pow(2).matrix();
		Eigen::VectorXd adapted_lr = 1 / (cumgrad2.array().sqrt() + 1e-8);

		if (k % (max_iter/10) == 0) {
			console << "(" << float(k) / max_iter << ")"
				<< "\n\t loss = " << loss.loss().sum()
				<< "\n\t grad = " << grad.transpose()
				<< "\n\t precond = " << (adapted_lr.array() * grad.array()).matrix().transpose()
				<< "\n\t theta = " << loss.theta().transpose() << std::endl;
		}

		double lr = 0.1;
		loss.update_theta(lr * (adapted_lr.array() * grad.array()));
	}

	console << std::endl;
	loss.Compute();
	print("likelihood", loss.loss().sum());
	print("theta", loss.theta());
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

	autodiff::VectorXreal theta(2 + 3);
	theta << 5.5, 2.1, 6.6, 1, 0.0;
	Model loss(theta);


	// ====================================================== //
	auto index = build_index_by_id(N_mapping);
	//std::vector<IndividualParameters> parameters;
	loss.add_individual_parameter(1.0, index);
	loss.add_individual_parameter(2.0, index);

	//parameters.push_back(IndividualParameters(1.0, index));
	//parameters.push_back(IndividualParameters(2.0, index));

	// ====================================================== //


	loss.AddData("X", X);
	loss.AddData("y", y, N_mapping);
	loss.AddData("time", time, N_mapping);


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


	GD(loss);
	theta = loss.theta();

	ParameterView<real> par(theta);
	VectorXreal mean = par.vector(2);
	MatrixXreal cov = par.cov(2);
	print("mean", mean);
	print("cov", cov);


	return 0;

}