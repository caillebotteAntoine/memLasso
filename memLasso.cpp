
#include "src/ast.hpp"

//using Eigen::MatrixXd;
#include <fastad>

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


int main() {

	//Eigen::VectorXd yy(3);
	//yy << 1, 2, 3;

	//Eigen::VectorXd parind0(3);
	//parind0 << 1, 2, 3;

	//Context ctx(3);
	//ctx.data["y"] = yy;
	//ctx.params["parind0"] = parind0;


	//Node* ny = new Variable("y");
	//Node* np0 = new Variable("parind0");

	//Node* f = binary_ops["+"](ny, np0);


	//console << "Result: " << f->eval(ctx).transpose() << std::endl;

	////MatrixXd m(2, 2);
	////m(0, 0) = 3;
	////m(1, 0) = 2.5;
	////m(0, 1) = -1;
	////m(1, 1) = m(1, 0) + m(0, 1);
	////std::cout << m << std::endl;


 //   using namespace ad;
 //   // Create data matrix.
 //   Eigen::MatrixXd X(5, 2);
 //   X << 1, 10, 2, 20, 3, 30, 4, 40, 5, 50;
 //   Eigen::VectorXd y(5);
 //   y << 32, 64, 96, 128, 160; // y=2*x1+3*x2

 //   // Generating buffer.
 //   Eigen::VectorXd theta_data(2, 1);
 //   theta_data << 1, 2;
 //   Eigen::VectorXd theta_adj(2, 1);
 //   theta_adj.setZero(); // Set adjoints to zeros.

 //   // Initialize variable.
 //   VarView<double, mat> theta(theta_data.data(), theta_adj.data(), 2, 1);

 //   // Create expr. Use a row buffer to store data. Then we only need to manipulate data when
 //   // looping.
 //   Eigen::VectorXd x_row_buffer = X.row(0);
 //   auto xi = constant_view(x_row_buffer.data(), 1, X.cols());
 //   Eigen::VectorXd y_row_buffer = y.row(0);
 //   auto yi = constant_view(y_row_buffer.data(), 1, y.cols());
	//auto expr = bind(pow<2>(yi - dot(xi, theta))); // ||yi - xi*theta||^2
 //   //auto expr = bind(sum(pow<2>(yi - dot(xi, theta)))); // ||yi - xi*theta||^2

 //   

 //   // Seed
 //   Eigen::MatrixXd seed(1, 1);
 //   seed.setOnes(); // Usually seed is 1. DONT'T FORGET!

	//// Loop for gradient descent.
 //   for (int k = 0; k < 10; ++k) {
 //       // Reset adjoint to zero before each gradient calculation.
 //       theta_adj.setZero();
 //       // Loop over each row to calulate loss.
 //       double loss = 0;
 //       for (int i = 0; i < X.rows(); ++i) {
 //           x_row_buffer = X.row(i);
 //           y_row_buffer = y.row(i);
 //           //console << i << " xi = " << x_row_buffer << ", yi = " << y_row_buffer << std::endl;


 //           auto f = autodiff(expr, seed.array());
 //           loss += f.coeff(0);
 //       }

 //       // Print results.
 //       std::cout << "loss: " << loss << std::endl; // 6655
 //       std::cout << theta.get().transpose() << std::endl;      //[1, 2]
 //       std::cout << theta.get_adj().transpose() << std::endl;  //[-1210, -12100]

	//	// Gradient descent update.
 //       double lr = 0.0001;
	//	theta_data -= lr * theta.get_adj();

 //   }

 //   // prediction of y
	//Eigen::VectorXd y_pred = X * theta_data;
	//std::cout << "y_pred: " << y_pred.transpose() << std::endl;




    //
    constexpr int P = 3;
    constexpr int N = 5;

    /* =========================
       Données
       ========================= */

    Eigen::MatrixXd _X(P, N);
    _X << 1, 2, 3, 4, 5,
        2, 1, 0, 1, 2,
        0, 1, 0, 1, 0;
	print_vec("_X", _X);

	Eigen::VectorXd _b(P);
    Eigen::VectorXd _grad_b(P);
    _b << 0.5, 1, -1;
	_grad_b.setZero();
	print_vec("_b", _b);

    Eigen::VectorXd _a(1,1);
	Eigen::VectorXd _grad_a(1, 1);
    _a << 1.2;
	_grad_a.setZero();
	print_vec("_a", _a);


    Eigen::VectorXd parind0 = _X.transpose() * _b;
	parind0.array() += _a(0,0);
	print_vec("parind0", parind0);

	_a.setZero();
	_b.setZero();	

	// AD variables
	auto X = ad::constant(_X.transpose());
	ad::VarView<double, ad::scl> a(_a.data(), _grad_a.data());
	ad::VarView<double, ad::vec> b(_b.data(), _grad_b.data(), P);
	print_vec("X", X);
	console << "a(" << a.rows() << ", " << a.cols() << ") = " << a.get() <<  std::endl;
	print_vec("b", b);

    // Expression
	auto y = ad::constant_view(parind0.data(), parind0.rows());
	print_vec("y", y);
	auto y_hat = a + ad::dot(X,b);
	auto diff2 = ad::pow<2>(y - y_hat);
    auto loss = bind((diff2));

    // Seed
	Eigen::Array<double, Eigen::Dynamic, 1> seed2(parind0.rows());
	seed2.setOnes(); // Set seed to ones.

	auto f2 = ad::autodiff(loss, seed2.array());
	for (int k = 0; k < 1000; ++k) {
		// Reset adjoint to zero before each gradient calculation.
		_grad_a.setZero();
		_grad_b.setZero();
		// Forward and backward evaluation
		f2 = ad::autodiff(loss, seed2.array());

		// Gradient descent update.
		double lr = 0.01;
		_a -= lr * _grad_a;
		_b -= lr * _grad_b;
	}

	console << "loss = " << f2.transpose() << std::endl;
	console << "_grad_a = " << _grad_a << std::endl;
	console << "_grad_b = " << _grad_b.transpose() << std::endl;
	print_vec("_a", _a);
	print_vec("_b", _b);


	return 0;






}