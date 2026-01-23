
#include "ast.hpp"
using namespace Rcpp;

Node::Node() : id(node_count++) {}

Node* parse_expr(SEXP expr) {
  if (Rf_isNumeric(expr)) {
    // Rcpp::Rcout << "Processing NUMERIC expression : " << REAL(expr)[0] << std::endl;
    return new Constant(REAL(expr)[0]);
  }

  if (Rf_isSymbol(expr)) {
    
    std::string varname = CHAR(PRINTNAME(expr));
    // Rcpp::Rcout << "Processing SYMBOL expression : " << varname << std::endl;
    return new Variable(varname);
  }

  // checking if expr  is a language S-expression
  // ie formulae like
  if (TYPEOF(expr) == LANGSXP) {
    
    // extracting elements of the expression
    SEXP op = CAR(expr); // first element
    SEXP args = CDR(expr); // rest of the elements

    std::string opname = CHAR(PRINTNAME(op));
    // Rcpp::Rcout << "Processing LANGSXP expression : " << opname << std::endl;

    if (opname == "(")
      return parse_expr(CAR(args));

    if (opname == "+")
      return new Add(parse_expr(CAR(args)),
                     parse_expr(CADR(args)));

    if (opname == "*")
      return new Mul(parse_expr(CAR(args)),
                     parse_expr(CADR(args)));

    if (opname == "/")
      return new Div(parse_expr(CAR(args)),
                     parse_expr(CADR(args)));

    if (opname == "-")
      return new Sub(parse_expr(CAR(args)),
                     parse_expr(CADR(args)));

    // if (opname == "^") {
    //   Node* base = parse_expr(CAR(args));
    //   double p = REAL(CADR(args))[0];
    //   return new Pow(base, p);
    // }
    stop("Unsupported expression : " + opname);

  }

  stop("Element is not LANGSXP, SYMBOL or NUMERIC");
}

NumericVector optimize_dsl(
    SEXP expr,
    List data,
    List params,
    int n_iter
) {
  Node* ast = parse_expr(expr);

  Context ctx;
  CharacterVector names = data.names();
  for (int i = 0; i < data.size(); ++i) {
    std::string key = Rcpp::as<std::string>(names[i]);

    // Rcpp::Rcout << "Data : " << key << std::endl;
    NumericVector d = data[i];
    //TODO:check if data vectors have same size
    ctx.data[key] =   Rcpp::as<Eigen::VectorXd>(d);
    ctx.size = ctx.data[key].size();
  }

  names = params.names();
  for (int i = 0; i < params.size(); ++i) {
    std::string key = Rcpp::as<std::string>(names[i]);
    
    // Rcpp::Rcout << "Param : " << key << std::endl;
    NumericVector p = params[i];
    ctx.params[key] =  Rcpp::as<Eigen::VectorXd>(p);
  }

  // print_context(ctx);

  // Eigen::VectorXd x(3);
  // x << 1.0, 2.0, 3.0;
  // Eigen::VectorXd y(1);
  // y << 2.0;
  // // Rcpp::Rcout << x / y << std::endl;
  // Rcpp::Rcout << x.cwiseQuotient(y) << std::endl;
  // Rcpp::Rcout << x * y << std::endl;
  // Rcpp::Rcout << x + y << std::endl;
  
  // Rcpp::Rcout << "Starting evaluation" << std::endl;
  // double result = ast->eval(ctx);
  // NumericVector res(1);
  // res[0] = result;
  // ast->eval(ctx);
  Eigen::VectorXd result;
  for (int iter = 0; iter < n_iter; ++iter) {
    result = ast->eval(ctx);
  }
  // Rcpp::Rcout <<  result.transpose() << std::endl;
  // Rcpp::Rcout << result.size() << std::endl;
  NumericVector res(result.size());
  // res = Rcpp::as<NumericVector>(result);
  for (int i = 0; i < result.size(); ++i) {
    res[i] = result[i];
  }
  return res;
}


