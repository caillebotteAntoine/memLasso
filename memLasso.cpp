// C++ includes
#include <iostream>

// autodiff include
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/real.hpp>
#include <autodiff/forward/real/eigen.hpp>
using namespace autodiff;

#define console std::cout



constexpr int P = 3;
constexpr int N = 1;
constexpr int J = 8;

void gen_data(
	Eigen::VectorXd &y,
	std::vector<int> &J_mapping,
	std::vector<int> &N_mapping,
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






void print_vec(const char* n, Eigen::VectorXd x) {

	console << n << "("
		<< x.rows() << ", "
		<< x.cols() << ") = "
		<< x.transpose() << std::endl;
}

void print_vec(const char* n, Eigen::MatrixXd x) {

	console << n << "("
		<< x.rows() << ", "
		<< x.cols() << ") = "
		<< x << std::endl;
}

template <typename type>
void print_vec(const char* n, type x) {

	console << n << "("
		<< x.rows() << ", "
		<< x.cols() << ") = "
		<< x.get().transpose() << std::endl;
}




// The single-variable function for which derivatives are needed
dual f1(dual x)
{
	return 1 + x + x * x + 1 / x + log(x);
}


void ad_example_1() {

	dual x = 2.0;                                 // the input variable x
	dual u = f1(x);                                // the output variable u

	double dudx = derivative(f1, wrt(x), at(x));   // evaluate the derivative du/dx

	std::cout << "u = " << u << std::endl;        // print the evaluated output u
	std::cout << "du/dx = " << dudx << std::endl; // print the evaluated derivative du/dx

}

real f2(const ArrayXreal& x)
{
	return (x * x.exp()).sum(); // sum([xi * exp(xi) for i = 1:5])
}

void ad_example_2() {

	ArrayXreal x(5);                            // the input array x with 5 variables
	x << 1, 2, 3, 4, 5;                         // x = [1, 2, 3, 4, 5]

	real u;
	Eigen::VectorXd g;                                 // the output scalar u = f(x) evaluated together with gradient below

	gradient(f2, wrt(x), at(x), u, g); // evaluate the function value u and its gradient vector g = du/dx

	std::cout << "u = " << u << std::endl;      // print the evaluated output u
	std::cout << "g = " << g.transpose() << std::endl;    // print the evaluated gradient vector g = du/dx

}

real f3(const ArrayXreal& x, const ArrayXreal& p, const real& q)
{
	return (x * x).sum() * p.sum()/p.size() * exp(q); // sum([xi * xi for i = 1:5]) * sum(p) * exp(q)
}

void ad_example_3() {

	ArrayXreal x(5);    // the input vector x with 5 variables
	x << 1, 2, 3, 4, 5; // x = [1, 2, 3, 4, 5]

	ArrayXreal p(3);    // the input parameter vector p with 3 variables
	p << 1, 2, 3;       // p = [1, 2, 3]

	real q = -2;        // the input parameter q as a single variable

	real u;             // the output scalar u = f(x, p, q) evaluated together with gradient below

	Eigen::VectorXd gx;
	gradient(f3, wrt(x), at(x, p, q), u, gx);       // evaluate the function value u and its gradient vector gx = du/dx
	Eigen::VectorXd gp;
	gradient(f3, wrt(p), at(x, p, q), u, gp);       // evaluate the function value u and its gradient vector gp = du/dp
	Eigen::VectorXd gq;
	gradient(f3, wrt(q), at(x, p, q), u, gq);       // evaluate the function value u and its gradient vector gq = du/dq
	Eigen::VectorXd gqpx;
	gradient(f3, wrt(q, p, x), at(x, p, q), u, gqpx); // evaluate the function value u and its gradient vector gqpx = [du/dq, du/dp, du/dx]

	std::cout << "u = " << u << std::endl;       // print the evaluated output u
	std::cout << "gx = " << gx.transpose() << std::endl;   // print the evaluated gradient vector gx = du/dx
	std::cout << "gp = " << gp.transpose() << std::endl;   // print the evaluated gradient vector gp = du/dp
	std::cout << "gq = " << gq.transpose() << std::endl;   // print the evaluated gradient vector gq = du/dq
	std::cout << "gqpx = " << gqpx.transpose() << std::endl; // print the evaluated gradient vector gqpx = [du/dq, du/dp, du/dx]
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
	const real& a,
	const real& b,
	//const VectorXreal& Xi,
	const VectorXreal& yi,
	const VectorXreal& ti
) {

	VectorXreal yi_hat =  m(a,b,ti);
	VectorXreal diffi = yi - yi_hat;
	VectorXreal loss = diffi.array().pow(2);

	return loss.mean();
}


int main() {
	ad_example_1();
	ad_example_2();
	ad_example_3();
	// ======================================================= //
	
	// Generate data
	Eigen::VectorXd y;
	Eigen::MatrixXd X;
	Eigen::VectorXd time;
	std::vector<int> J_mapping;
	std::vector<int> N_mapping;
	gen_data(y, J_mapping, N_mapping, X, time);

	print_vec("y", y);
	print_vec("X", X);
	print_vec("time", time);



	VectorXreal beta(P);
	beta << 0, 0, 0;
	real a = 0.0;
	real b = 0.0;
	real value = 0.0;
	Eigen::VectorXd g;

	
	//value = likelihood(a,b,y,time);// beta, a, b, X, y, time);

	gradient(likelihood, wrt(beta, a, b), at(a, b, y, time), value, g);

	console << "likelihood = " << value << std::endl;
	console << "grad = " << g.transpose() << std::endl;
	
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