
#pragma once
#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>


// simple example of creating two matrices and
// returning the result of an operation on them
//
// via the exports attribute we tell Rcpp to make this function
// available from R
//
// Eigen::MatrixXd rcppeigen_hello_world();

//` rcppeigen_linear_regression
// Eigen::VectorXd rcppeigen_linear_regression(
//     const Eigen::MatrixXd& X,
//     const Eigen::VectorXd& y
// ) {
//     // beta = (X'X)^(-1) X'y
//     Eigen::MatrixXd XtX = X.transpose() * X;
//     Eigen::MatrixXd XtX_inv = XtX.inverse();
//     Eigen::VectorXd Xty = X.transpose() * y;
//     Eigen::VectorXd beta = XtX_inv * Xty;
//     return beta;
// }