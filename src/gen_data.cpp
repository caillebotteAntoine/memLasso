

#include "CSVLogger.hpp"
#include "grad_examples.hpp"

void gen_data(
	Eigen::VectorXd& y,
	std::vector<int>& J_mapping,
	std::vector<int>& N_mapping,
	Eigen::MatrixXd& X,
	Eigen::VectorXd& time
) {

	constexpr int P = 3;
	constexpr int N = 100;
	constexpr int J = 5;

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

	CSVLogger<Eigen::VectorXd> logger;
	logger.open("data.csv", 5);
	for (int i = 0; i < N * J; ++i) {
		Eigen::VectorXd data(5);
		data << y(i), time(i), b(N_mapping[i]), a(N_mapping[i]), N_mapping[i];
		logger.log(data);
	}
}

