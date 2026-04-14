#ifndef FIT_H
#define FIT_H

#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>

//' Does something
//' @name do_it
//' @param i something
// [[Rcpp::export]]
Rcpp::NumericVector optimize_dsl(
    SEXP expr,
    Rcpp::List data,
    Rcpp::List params,
    Rcpp::NumericVector id_mapping,
    int n_iter
);


#endif // FIT_H
