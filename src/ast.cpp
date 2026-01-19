
#include "ast.hpp"
using namespace Rcpp;

Node::Node() : id(node_count++) {}


Node* parse_expr(SEXP expr) {
  if (Rf_isNumeric(expr)) {
    Rcpp::Rcout << "Processing NUMERIC expression : " << REAL(expr)[0] << std::endl;
    Eigen::VectorXd val(1);
    val[0] = REAL(expr)[0];
    return new Constant(val);
  }

  if (Rf_isSymbol(expr)) {
    
    std::string varname = CHAR(PRINTNAME(expr));
    Rcpp::Rcout << "Processing SYMBOL expression : " << varname << std::endl;
    return new Variable(varname);
  }

  // checking if expr  is a language S-expression
  // ie formulae like
  if (TYPEOF(expr) == LANGSXP) {
    
    // extracting elements of the expression
    SEXP op = CAR(expr); // first element
    SEXP args = CDR(expr); // rest of the elements

    std::string opname = CHAR(PRINTNAME(op));
    Rcpp::Rcout << "Processing LANGSXP expression : " << opname << std::endl;

    if (opname == "+")
      return new Add(parse_expr(CAR(args)),
                     parse_expr(CADR(args)));

    // if (opname == "-")
    //   return new Sub(parse_expr(CAR(args)),
    //                  parse_expr(CADR(args)));

    // if (opname == "*")
    //   return new Mul(parse_expr(CAR(args)),
    //                  parse_expr(CADR(args)));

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

    Rcpp::Rcout << "Data : " << key << std::endl;
    NumericVector d = data[i];

    ctx.data[key] =   Rcpp::as<Eigen::VectorXd>(d);
  }

  names = params.names();
  for (int i = 0; i < params.size(); ++i) {
    std::string key = Rcpp::as<std::string>(names[i]);
    
    Rcpp::Rcout << "Param : " << key << std::endl;
    NumericVector p = params[i];
    ctx.params[key] =  Rcpp::as<Eigen::VectorXd>(p);
  }

  print_context(ctx);
  
  Rcpp::Rcout << "Starting evaluation" << std::endl;
  // double result = ast->eval(ctx);
  // NumericVector res(1);
  // res[0] = result;
  ast->eval(ctx);
  // Eigen::VectorXd result = ast->eval(ctx);
  // NumericVector res(result.size());
  // for (int i = 0; i < result.size(); ++i) {
  //   res[i] = result[i];
  // }
  return NumericVector::create(0);
}


