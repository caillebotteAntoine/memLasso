// ast.hpp
#pragma once
#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>

#include <unordered_map>
#include <string>
#include <cmath>


struct Context {

  Context() : size(4) {}

  int size; // common size of vectors
  std::unordered_map<std::string, Eigen::VectorXd> params;
  std::unordered_map<std::string, Eigen::VectorXd> data;
};

void print_context(const Context& ctx)
{
  Rcpp::Rcout << "Parameters:" << std::endl;
  for (const auto& p : ctx.params) {
    Rcpp::Rcout << "  " << p.first << " : " << p.second.transpose() << std::endl;
  }
  Rcpp::Rcout << "Data (" << ctx.size << "):" << std::endl;
  for (const auto& d : ctx.data) {
    Rcpp::Rcout << "  " << d.first << " : " << d.second.transpose() << std::endl;
  }
}

struct Node {
  static int node_count;
  int id;
  
  Node();
  virtual Eigen::VectorXd eval(const Context& ctx) const = 0;
  virtual ~Node() {}
};

int Node::node_count = 0;

struct Constant : Node {
  double value;
  Constant(double v) : value(v) {}
  Eigen::VectorXd eval(const Context& ctx) const override {

    // Rcpp::Rcout << value << "(" << id << ")" << std::endl;
    
    return Eigen::VectorXd::Constant(ctx.size, value);
  }
};
struct Variable : Node {
  std::string name;
  Variable(const std::string& n) : name(n) {}

  Eigen::VectorXd eval(const Context& ctx) const override {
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

  Eigen::VectorXd eval(const Context& ctx) const override {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);
    
    // Rcpp::Rcout << left_val.transpose() << "(" << left->id << ") + ";
    // Rcpp::Rcout << right_val.transpose() << "(" << right->id << ")" << std::endl;

    return left_val + right_val;
  }
};
struct Sub : Node {
  Node* left;
  Node* right;

  Sub(Node* l, Node* r) : left(l), right(r) {}
  Eigen::VectorXd eval(const Context& ctx) const override {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);
    
    // Rcpp::Rcout << left_val.transpose() << "(" << left->id << ") - ";
    // Rcpp::Rcout << right_val.transpose() << "(" << right->id << ")" << std::endl;

    return left_val - right_val;
  }
};

struct Neg : Node {
  Node* child;

  Neg(Node* c) : child(c) {}
  Eigen::VectorXd eval(const Context& ctx) const override {
    Eigen::VectorXd child_val = child->eval(ctx);
    return -child_val;
  }
};

struct Mul : Node {
  Node* left;
  Node* right;

  Mul(Node* l, Node* r) : left(l), right(r) {}
  
  Eigen::VectorXd eval(const Context& ctx) const override {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);
    
    // Rcpp::Rcout << left_val.transpose() << "(" << left->id << ") * ";
    // Rcpp::Rcout << right_val.transpose() << "(" << right->id << ")" << std::endl;

    auto output = left_val.array() * right_val.array();// Hadamard
    return output.matrix();
  }
};

struct Div : Node {
  Node* left;
  Node* right;

  Div(Node* l, Node* r) : left(l), right(r) {}
  
  Eigen::VectorXd eval(const Context& ctx) const override {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);
    
    // Rcpp::Rcout << left_val.transpose() << "(" << left->id << ") / ";
    // Rcpp::Rcout << right_val.transpose() << "(" << right->id << ")" << std::endl;
    auto output = left_val.array() / right_val.array();
    return output.matrix();
  }
};


struct Exp : Node {
  Node* child;

  Exp(Node* c) : child(c) {}
  
  Eigen::VectorXd eval(const Context& ctx) const override {
    Eigen::VectorXd child_val = child->eval(ctx);

    auto output = child_val.array().exp();
    return output.matrix();
  }
};




struct Log : Node {
  Node* child;

  Log(Node* c) : child(c) {}
  
  Eigen::VectorXd eval(const Context& ctx) const override {
    Eigen::VectorXd child_val = child->eval(ctx);

    auto output = child_val.array().log();
    return output.matrix();
  }
};





// struct Pow : Node {
//   Node* base;
//   int power;

//   Pow(Node* b, Eigen::VectorXd p) : base(b), power(p) {}

//   double eval(const Context& ctx) const override {
//     Eigen::VectorXd base_val = base->eval(ctx);

//     //Rcpp::Rcout << base_val << "(" << base->id << ") ^ ";
//     //Rcpp::Rcout << power << std::endl;

//     return Eigen::pow(base_val, power);
//   }
// };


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






