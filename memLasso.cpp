
#include "src/ast.hpp"

//using Eigen::MatrixXd;

int main() {

	Eigen::VectorXd y(3);
	y << 1, 2, 3;

	Eigen::VectorXd parind0(3);
	parind0 << 1, 2, 3;

	Context ctx(3);
	ctx.data["y"] = y;
	ctx.params["parind0"] = parind0;


	Node* ny = new Variable("y");
	Node* np0 = new Variable("parind0");

	Node* f = binary_ops["+"](ny, np0);


	console << "Result: " << f->eval(ctx).transpose() << std::endl;

	//MatrixXd m(2, 2);
	//m(0, 0) = 3;
	//m(1, 0) = 2.5;
	//m(0, 1) = -1;
	//m(1, 1) = m(1, 0) + m(0, 1);
	//std::cout << m << std::endl;
}