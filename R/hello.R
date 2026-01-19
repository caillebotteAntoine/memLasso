#' @useDynLib testDSLandAST, .registration = TRUE
#' @importFrom Rcpp sourceCpp
#' @import RcppEigen
NULL

#' Hello, world!
#' @export
hello <- function() {
  print("Hello, world!")
}
