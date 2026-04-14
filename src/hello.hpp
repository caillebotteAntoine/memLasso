
#pragma once
#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <autodiff/forward/dual.hpp>


// simple example of creating two matrices and
// returning the result of an operation on them
//
// [[Rcpp::export]]
Eigen::MatrixXd rcppeigen_hello_world();

