
#include "fit.hpp"

using namespace Rcpp;

#include "IndividualParameters.hpp"
#include "Model.hpp"
#include "ModelBuilder.hpp"
#include "algorithm.hpp"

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
    int nargs = Rf_length(args);
    std::string opname = CHAR(PRINTNAME(op));
    // Rcpp::Rcout << "Processing LANGSXP expression : " << opname << std::endl;

    if (opname == "(")
      return parse_expr(CAR(args));

    // special case for '-' operator (unary and binary)
    if (opname == "-") {
      if (nargs == 1)
        return new Neg(parse_expr(CAR(args)));
      if (nargs == 2)
        return new Sub(parse_expr(CAR(args)),
                      parse_expr(CADR(args)));
      stop("'-' expects 1 or 2 arguments");
    }

    // function calls - unary operators
    if (unary_ops.count(opname)) {
      if (nargs != 1)
        stop("Unary operator " + opname + " expects 1 argument but got " + std::to_string(nargs));
      return unary_ops[opname](parse_expr(CAR(args)));
    }

    // binary operators
    if (binary_ops.count(opname)) {
      if (nargs != 2)
        stop("Binary operator " + opname + " expects 2 arguments but got " + std::to_string(nargs));
      return binary_ops[opname](
        parse_expr(CAR(args)),
        parse_expr(CADR(args)) // second element
      );
    }

    stop("Unsupported expression : " + opname);

  }

  stop("Element is not LANGSXP, SYMBOL or NUMERIC");
}



NumericVector optimize_dsl(
    SEXP expr,
    List data,
    List params,
    NumericVector id_mapping,
    int n_iter
) {
  Node* root = parse_expr(expr);

  std::vector<int> mapping = Rcpp::as<std::vector<int>>(id_mapping);
  auto index = build_index_by_id(mapping);
  Rcpp::Rcout << "Index created of size = " << index.size() << " !" << std::endl;

  ModelBuilder builder(index);

  // add data to the model
  CharacterVector names = data.names();
  for (int i = 0; i < data.size(); ++i) {
    std::string key = Rcpp::as<std::string>(names[i]);

    // Rcpp::Rcout << "Data : " << key << std::endl;
    NumericVector d = data[i];
    // TODO:check if data vectors have same size
    Eigen::VectorXd dd = Rcpp::as<Eigen::VectorXd>(d);
    builder.AddData(key, dd);
  }

  names = params.names();
  for (int i = 0; i < params.size(); ++i) {
    std::string key = Rcpp::as<std::string>(names[i]);

    // Rcpp::Rcout << "Param : " << key << std::endl;
    NumericVector p = params[i];
    Eigen::VectorXd pp = Rcpp::as<Eigen::VectorXd>(p);
    builder.AddIndividualParameter(key, pp);
  }

  builder.AddParameter(ParameterType::VECTOR, "mean", params.size());
  builder.AddParameter(ParameterType::COV, "cov", params.size(), params.size());
  builder.AddParameter(ParameterType::SCALAR, "var_residuals", 1);


  auto theta = builder.InitializeTheta();
  builder.CheckParameterMap(theta);
  Model* model = builder.Build(theta, root);
  Rcpp::Rcout << "Model created !" << std::endl;

  GradientDescent GD(model);
  GD.Run();
  //theta = model->theta();

  // Eigen::VectorXd result;
  // for (int iter = 0; iter < n_iter; ++iter) {
    // result = ast->eval(ctx);
  // }
  // Rcpp::Rcout <<  result.transpose() << std::endl;
  // Rcpp::Rcout << result.size() << std::endl;
  NumericVector res(theta.size());
  // cannot convert
  // NumericVector res = Rcpp::as<NumericVector>(theta);
  for (int i = 0; i < res.size(); ++i) {
      res[i] = (double)(theta(i));
  }
  return res;
}

