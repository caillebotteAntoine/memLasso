// C++ includes
#include <memory>
#include "utils.hpp"

using namespace autodiff;

#include "examples.hpp"
#include "grad_examples.hpp"
#include "ParameterView.hpp"
#include "src/ValueHolder.hpp"

#include "IndividualParameters.hpp"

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
	cumgrad2.setZero();
	Eigen::MatrixXd jacobian(N, theta.size());

	console << "starting gradient descent !" << std::endl;
	int max_iter = 2;
	for (int k = 0; k < max_iter; ++k) {

		console << "theta = " << theta.transpose() << std::endl;


		auto prior_grad = gradient(loss, wrt(theta), at(theta, holder, parameters), value, grad);
		for (int i = 0; i < N; i++) {
			for (auto& pair : holder) {
				pair.second->next(i);
			}
			
			jacobian.row(i) = grad.transpose();
		}

		// Gradient descent update.
		grad = jacobian.colwise().sum();
		cumgrad2 += grad.array().pow(2).matrix();
		Eigen::VectorXd adapted_lr = 1 / (cumgrad2.array().sqrt() + 1e-8);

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


real gaussian_test(
	const VectorXreal& theta,
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	std::vector<IndividualParameters>& parameters
)
{
	ParameterView<real> par(theta);
	VectorXreal mean = par.vector(2);
	MatrixXreal L = par.upper_triangular(2);

	console << "mean = " << mean.transpose() << std::endl;
	console << "cov = \n" << L*L.transpose() << std::endl << std::endl;

	auto out = LogGaussianDensity(
		parameters,
		mean,
		L
	);
	console << "out = \n" << out << std::endl << std::endl;

	return out.sum();

}

int main() {
	//ad_example_1();
	//ad_example_2();
	//ad_example_3();
	//ad_example_4();
	//eigen_map_buffer();
	example_gradient1();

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

	// 1. Définition d'une matrice (N, D) - ici 3x2
	Eigen::MatrixXd mat(3, 2);
	mat << 1, 10,
		2, 20,
		3, 30;

	// 2. Définition d'un vecteur ligne de taille D
	Eigen::VectorXd vec(2);
	vec << 1, 2;

	// 3. Soustraction du vecteur à chaque ligne
	std::cout << "x = \n" << mat << std::endl;
	std::cout << "mean = \n" << vec << std::endl;
	Eigen::MatrixXd  res = mat.rowwise() - vec.transpose();

	std::cout << "Résultat :\n" << res << std::endl;


	// ====================================================== //
	auto index = build_index_by_id(N_mapping);
	std::vector<IndividualParameters> parameters;
	parameters.push_back(IndividualParameters(1.0, index));
	parameters.push_back(IndividualParameters(2.0, index));

	autodiff::VectorXreal mean(2);
	mean << 2.0, 1.5;
	autodiff::MatrixXreal cov(2, 2);
	cov << 1, 0, 0, 2;
	console << "cov = \n" << cov << std::endl;
	autodiff::MatrixXreal L = cov.llt().matrixL();
	console << "L = \n" << L << std::endl;


	auto out = LogGaussianDensity(
		parameters,
		mean,
		L
	);


	// ====================================================== //

	std::unordered_map<std::string, std::unique_ptr<ValueHolder>> holder;

	add(holder, "X", X);
	add(holder, "y", y, N_mapping);
	add(holder, "time", time, N_mapping);

	autodiff::VectorXreal theta(2+3);
	theta << 0, 1, 1, 0.0, 2;

	autodiff::real value = 0.0;
	Eigen::VectorXd grad(theta.size());
	gradient(gaussian_test, wrt(theta), at(theta, holder, parameters), value, grad);
	std::cout << "grad\n" << grad << std::endl;
	//GD(gaussian_test, theta, holder, parameters);

	
	return 0;

}