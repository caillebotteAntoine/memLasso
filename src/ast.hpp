// ast.hpp
#pragma once
#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
// #include <RcppEigen.h>

#include <unordered_map>
#include <string>
#include <cmath>


struct Context {
  std::unordered_map<std::string, double> params;
  std::unordered_map<std::string, double> data;
};

void print_context(const Context& ctx)
{
  Rcpp::Rcout << "Parameters:" << std::endl;
  for (const auto& p : ctx.params) {
    Rcpp::Rcout << "  " << p.first << " : " << p.second << std::endl;
  }
  Rcpp::Rcout << "Data:" << std::endl;
  for (const auto& d : ctx.data) {
    Rcpp::Rcout << "  " << d.first << " : " << d.second << std::endl;
  }
}

struct Node {
  static int node_count;
  int id;
  
  Node();
  virtual double eval(const Context& ctx) const = 0;
  virtual ~Node() {}
};

int Node::node_count = 0;

struct Constant : Node {
  double value;
  Constant(double v) : value(v) {}
  double eval(const Context&) const override {

    Rcpp::Rcout << value << "(" << id << ")" << std::endl;
    
    return value;
  }
};
struct Variable : Node {
  std::string name;
  Variable(const std::string& n) : name(n) {}

  double eval(const Context& ctx) const override {
    // TODO : remove check for performance
    if (ctx.params.count(name))
      return ctx.params.at(name);
    if (ctx.data.count(name))
      return ctx.data.at(name);
    throw std::runtime_error("Unknown variable: " + name);
  }
};
struct Add : Node {
  Node* left;
  Node* right;

  Add(Node* l, Node* r) : left(l), right(r) {}

  double eval(const Context& ctx) const override {
    double left_val = left->eval(ctx);
    double right_val = right->eval(ctx);
    
    Rcpp::Rcout << left_val << "(" << left->id << ") + ";
    Rcpp::Rcout << right_val << "(" << right->id << ")" << std::endl;

    return left_val + right_val;
  }
};

struct Mul : Node {
  Node* left;
  Node* right;

  Mul(Node* l, Node* r) : left(l), right(r) {}

  double eval(const Context& ctx) const override {
    double left_val = left->eval(ctx);
    double right_val = right->eval(ctx);

    Rcpp::Rcout << left_val << "(" << left->id << ") * ";
    Rcpp::Rcout << right_val << "(" << right->id << ")" << std::endl;

    return left_val * right_val;
  }
};

struct Sub : Node {
  Node* left;
  Node* right;

  Sub(Node* l, Node* r) : left(l), right(r) {}

  double eval(const Context& ctx) const override {
    double left_val = left->eval(ctx);
    double right_val = right->eval(ctx);

    Rcpp::Rcout << left_val << "(" << left->id << ") - ";
    Rcpp::Rcout << right_val << "(" << right->id << ")" << std::endl;

    return left_val - right_val;
  }
};

struct Pow : Node {
  Node* base;
  double power;

  Pow(Node* b, double p) : base(b), power(p) {}

  double eval(const Context& ctx) const override {
    double base_val = base->eval(ctx);

    Rcpp::Rcout << base_val << "(" << base->id << ") ^ ";
    Rcpp::Rcout << power << std::endl;

    return std::pow(base_val, power);
  }
};


//' Does something
//' @name do_it
//' @param i something
// [[Rcpp::export]]
Rcpp::NumericVector optimize_dsl(
    SEXP expr,
    Rcpp::List data,
    Rcpp::List params,
    int n_iter = 1000,
    double lr = 1e-2
 );






