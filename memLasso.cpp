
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


Eigen::VectorXd sigmoid_array(Eigen::VectorXd p0, Eigen::VectorXd p1) {
	return p1.array() / (1.0 + (-p0.array()).exp());
}


int main() {


	/*Eigen::VectorXd parind0(3);
	parind0 << 1, 2, 3;
	Eigen::VectorXd parind1(3);
	parind1 << 3, 4, 3;

	console << "parind0: " << parind0.transpose() << std::endl;
	console << "parind1: " << parind1.transpose() << std::endl;

	Eigen::VectorXd y = sigmoid_array(parind0, parind1);

	console << "Sigmoid result: " << y.transpose() << std::endl;


	Context ctx(3);
	ctx.data["y"] = y;
	ctx.params["parind0"] = parind0;
	ctx.params["parind1"] = parind1;


	Node* ny = new Variable("y");
	Node* np0 = new Variable("parind0");
	Node* np1 = new Variable("parind1");
	Node* n1 = new Constant(1);

	console << "Building expression tree..." << std::endl;
	Node* neg = unary_ops["neg"](np0);
	console << neg->eval(ctx).transpose() << std::endl;
	Node* nexp = unary_ops["exp"](neg);
	console << nexp->eval(ctx).transpose() << std::endl;
	Node* nadd = binary_ops["+"](n1, nexp);
	console << nadd->eval(ctx).transpose() << std::endl;
	Node* f = binary_ops["/"](np1, nadd);
	console << f->eval(ctx).transpose() << std::endl;


	console << "y: " << y.transpose() << std::endl;
	console << "result: " << f->eval(ctx).transpose() << std::endl;*/












    
    constexpr int P = 10;
    constexpr int N = 500;

	Eigen::MatrixXd _X = Eigen::MatrixXd::Random(P, N);
	_X.transposeInPlace();
	//print_vec("_X", _X);

	Eigen::VectorXd _b = Eigen::VectorXd::Random(P);
	Eigen::VectorXd _b_true = _b;
    Eigen::VectorXd _grad_b(P);
    //_b << 0.5, 1, -1;
	_grad_b.setZero();
	//print_vec("_b", _b);

    Eigen::VectorXd _a(1,1);
	Eigen::VectorXd _grad_a(1, 1);
    _a << 1.2;
	_grad_a.setZero();
	print_vec("_a", _a);


    Eigen::VectorXd parind0 = _X * _b;
	parind0.array() += _a(0,0);
	//print_vec("parind0", parind0);

	_a.setZero();
	_b.setZero();

	// AD Variables
	auto X = ad::constant_view(_X.data(), _X.rows(), _X.cols());
	//auto X = ad::constant(_X.transpose());
	ad::VarView<double, ad::scl> a(_a.data(), _grad_a.data());
	ad::VarView<double, ad::vec> b(_b.data(), _grad_b.data(), P);
	/*print_vec("X", X);
	console << "a(" << a.rows() << ", " << a.cols() << ") = " << a.get() <<  std::endl;
	print_vec("b", b);*/

    // Expression
	auto y = ad::constant_view(parind0.data(), parind0.rows());
	//print_vec("y", y);
	auto y_hat = a + ad::dot(X,b);
	auto diff = y - y_hat;
	auto norm2 = ad::pow<2>(diff); 
    auto loss = bind(norm2);

    // Seed
	Eigen::Array<double, Eigen::Dynamic, 1> seed2(parind0.rows());
	seed2.setOnes(); // Set seed to ones.

	auto f2 = ad::autodiff(loss , seed2.array());
	for (int k = 0; k < 2; ++k) {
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

	console << "loss = " << f2.coeff(0) << std::endl;
	//console << "_grad_a = " << _grad_a << std::endl;
	console << "_grad_b = " << _grad_b.transpose() << std::endl;
	print_vec("_a", _a);
	console << "_b" << (_b - _b_true).sum() << std::endl;









	_a.setZero();
	_b.setZero();

	
	// component-wise

	// AD constants
	Eigen::MatrixXd _Xi_buffer = _X.row(0);
	auto Xi = ad::constant_view(_Xi_buffer.data(), 1, _Xi_buffer.cols());
	Eigen::MatrixXd _yi_buffer = parind0.row(0);
	auto yi = ad::constant_view(_yi_buffer.data(), 1, _yi_buffer.cols());
	//print_vec("Xi", Xi);
	//print_vec("yi", yi);

	// AD Variables
	ad::VarView<double, ad::scl> aa(_a.data(), _grad_a.data());
	ad::VarView<double, ad::mat> ba(_b.data(), _grad_b.data(), P, 1);
	//console << "a(" << aa.rows() << ", " << aa.cols() << ") = " << aa.get() << std::endl;
	//print_vec("b", ba);
	
	// Expression
	auto yi_hat = aa + ad::dot(Xi, ba);
	auto diffi = yi - yi_hat;
	auto norm2i = ad::pow<2>(diffi);
	auto loss_expr = ad::bind(norm2i);
	
	// Seed
	Eigen::MatrixXd seed(1, 1);
	seed.setOnes();

	double likelihood = 0.0;
	
	for (int k = 0; k < 100; ++k) {
		// Reset adjoint to zero before each gradient calculation.
		_grad_a.setZero();
		_grad_b.setZero();
		likelihood = 0.0;

		for (int i = 0; i < _X.rows(); ++i) {
			_Xi_buffer = _X.row(i);
			_yi_buffer = parind0.row(i);

			auto f = ad::autodiff(loss_expr, seed.array());
			likelihood += f.coeff(0);
		}

		// Gradient descent update.
		double lr = 0.0001;
		_a -= lr * _grad_a;
		_b -= lr * _grad_b;
	}

	console << "likelihood = " << likelihood << std::endl;
	console << "_grad_a = " << _grad_a << std::endl;
	//console << "_grad_b = " << _grad_b.transpose() << std::endl;
	print_vec("_a", _a);
	console << "_b" << (_b - _b_true).sum() << std::endl;

	
	
	return 0;






}