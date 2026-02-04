// likelihood.hpp
#pragma once
#ifndef LIKELIHOOD_H
#define LIKELIHOOD_H

//#define rstudio

#ifdef rstudio

#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#define console Rcpp::Rcout;

#else

#include <iostream>
#include <Eigen/Dense>
#define console std::cout

#endif // rstudio


class Function {

public:
	Function() {};
	~Function() {};

private:

	const double* grad;


};



class GaussianDensity : Function {



private:
	const Eigen::VectorXd mean;
	const Eigen::MatrixXd cov;




};





#endif // LIKELIHOOD_H

