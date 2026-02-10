

#include "grad_examples.hpp"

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
	Eigen::VectorXd a = RandomGenerator::Gaussian(N, 2, 1);

	X = Eigen::MatrixXd::Random(P, N);
	X.transposeInPlace();

	Eigen::VectorXd beta = Eigen::VectorXd::Random(P);
	beta << -0.5, 0.5, 0.25;
	beta.setZero();

	Eigen::VectorXd b = RandomGenerator::Gaussian(N, 4.0, 2).array() + (X * beta).array();



	y.resize(N * J);
	y.setZero();

	J_mapping.resize(N * J);
	N_mapping.resize(N * J);


	for (int i = 0; i < N; ++i) {
		for (int j = 0; j < J; ++j) {
			y(i * J + j) = a(i) + b(i) * time(i * J + j);
			J_mapping[i * J + j] = i * J + j;
			N_mapping[i * J + j] = i;
		}
	}

	y += RandomGenerator::Gaussian(N * J, 0.0, 1.0);

	CSVLogger logger;
	logger.open("data.csv", 5);
	for (int i = 0; i < N * J; ++i) {
		Eigen::VectorXd data(5);
		data << y(i), time(i), b(N_mapping[i]), a(N_mapping[i]), N_mapping[i];
		logger.log(data);
	}
}



autodiff::VectorXreal m(
	const autodiff::VectorXreal& a,
	const autodiff::VectorXreal& b,
	const autodiff::VectorXreal& ti
) {

	return a.array() + b.array() * ti.array();
}


autodiff::real likelihood(
	//const VectorXreal& beta,
	const autodiff::VectorXreal& theta,
	//const VectorXreal& Xi,
	const Eigen::VectorXd& yi,
	const Eigen::VectorXd& ti,
	const Eigen::VectorXd& a,
	const Eigen::VectorXd& b
) {
	ParameterView<autodiff::real> par(theta);
	/*console << " m eval " << std::endl;
	print("a", a);
	print("b", b);
	print("ti", ti);
	print("yi", yi);
	console << std::endl;*/

	double var_residuals = 1.0;

	autodiff::VectorXreal yi_hat = m(a, b, ti);
	autodiff::VectorXreal diffi = yi - yi_hat;
	autodiff::VectorXreal loss =  diffi.array().pow(2) / var_residuals + log(2 * M_PI * var_residuals);

	return -0.5 * loss.sum();
}

autodiff::real likelihood_warp(
	const autodiff::VectorXreal& theta,
	std::unordered_map<std::string, std::unique_ptr<ValueHolder>>& holder,
	std::vector<IndividualParameters>& parameters
)
{
	const Eigen::VectorXd& yi = holder.at("y")->view();
	const Eigen::VectorXd& ti = holder.at("time")->view();
	const Eigen::VectorXd& a = parameters[0].view();
	const Eigen::VectorXd& b = parameters[1].view();

	return likelihood(theta, yi, ti, a, b);
}


