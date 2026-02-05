// C++ includes
#include <iostream>

// autodiff include
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/real.hpp>
#include <autodiff/forward/real/eigen.hpp>
using namespace autodiff;

#define console std::cout





constexpr int P = 3;
constexpr int N = 100;
constexpr int J = 8;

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
		<< x.transpose() << std::endl;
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
	return (x * x).sum() * p.sum() / p.size() * exp(q); // sum([xi * xi for i = 1:5]) * sum(p) * exp(q)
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
	//std::cout << "gq = " << gq.transpose() << std::endl;   // print the evaluated gradient vector gq = du/dq
	std::cout << "gqpx = " << gqpx.transpose() << std::endl; // print the evaluated gradient vector gqpx = [du/dq, du/dp, du/dx]
}



class f4_class {
public:
	std::unordered_map<std::string, ArrayXreal> variables;

	f4_class() {};

	void add(std::string name, ArrayXreal x)
	{
		variables.emplace(name, x);
	}

	ArrayXreal at(std::string name)
	{
		return variables.at(name);
	}

};

real f4(f4_class& variables)
{
	auto x = variables.at("x");
	auto p = variables.at("p");


	return (x * x).sum() * p.sum() / p.size(); // sum([xi * xi for i = 1:5]) * sum(p) * exp(q)
}
void ad_example_4() {

	ArrayXreal x(5);    // the input vector x with 5 variables
	x << 1, 2, 3, 4, 5; // x = [1, 2, 3, 4, 5]

	ArrayXreal p(3);    // the input parameter vector p with 3 variables
	p << 1, 2, 3;       // p = [1, 2, 3]

	real u;             // the output scalar u = f(x, p, q) evaluated together with gradient below

	f4_class variables;
	variables.add("x", x);
	variables.add("p", p);
	

	Eigen::VectorXd gx;
	gradient(f4, wrt(x), at(variables), u, gx);       // evaluate the function value u and its gradient vector gx = du/dx
	Eigen::VectorXd gp;
	gradient(f4, wrt(p), at(variables), u, gp);       // evaluate the function value u and its gradient vector gp = du/dp
	Eigen::VectorXd gqpx;
	gradient(f4, wrt(p, x), at(variables), u, gqpx); // evaluate the function value u and its gradient vector gqpx = [du/dq, du/dp, du/dx]

	std::cout << "u = " << u << std::endl;       // print the evaluated output u
	std::cout << "gx = " << gx.transpose() << std::endl;   // print the evaluated gradient vector gx = du/dx
	std::cout << "gp = " << gp.transpose() << std::endl;   // print the evaluated gradient vector gp = du/dp
	std::cout << "gqpx = " << gqpx.transpose() << std::endl; // print the evaluated gradient vector gqpx = [du/dq, du/dp, du/dx]
}

