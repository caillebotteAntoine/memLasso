#ifndef DO_IT_H
#define DO_IT_H

#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
using console = Rcpp::Rcout;

//' Does something
//' @name do_it
//' @param i something
// [[Rcpp::export]]
int do_it(const int i);


//' Does something
//' @name do_it
//' @param i something
// [[Rcpp::export]]
Rcpp::NumericVector optimize_dsl(
    SEXP expr,
    Rcpp::List data,
    Rcpp::List params,
    int n_iter = 1000
 );




#endif // DO_IT_H
