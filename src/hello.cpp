#include "hello.hpp"

using namespace Rcpp;
using namespace autodiff;

// The single-variable function for which derivatives are needed
dual f(dual x)
{
  return 1 + x + x * x + 1 / x + log(x);
}

Eigen::MatrixXd rcppeigen_hello_world() {

    dual x = 2.0;                                 // the input variable x
    dual u = f(x);                                // the output variable u

    double dudx = derivative(f, wrt(x), at(x));   // evaluate the derivative du/dx

    Rcpp::Rcout << "u = " << u << std::endl;        // print the evaluated output u
    Rcpp::Rcout << "du/dx = " << dudx << std::endl; // print the evaluated derivative du/dx


    Eigen::MatrixXd m1 = Eigen::MatrixXd::Identity(3, 3);
    Eigen::MatrixXd m2 = Eigen::MatrixXd::Zero(3, 3);
    for (auto i=0; i<m2.rows(); i++)
        for (auto j=0; j<m2.cols(); j++)
            m2(i,j) = R::rnorm(0, 1);

    return m1 + 3 * (m1 + m2);
}

