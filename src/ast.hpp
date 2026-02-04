// ast.hpp
#pragma once
#ifndef AST_H
#define AST_H
/*
//#define rstudio

#ifdef rstudio

#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#define console Rcpp::Rcout;
// [[Rcpp::depends(RcppFastAD)]]
#include <fastad>

#else

#include <iostream>
#include <Eigen/Dense>
#include <fastad>
#define console std::cout

#endif // rstudio


#include "ValueHolder.hpp"

#include <functional>
#include <unordered_map>
#include <string>
#include <cmath>


using Params_scalar = VariableHolder<ad::scl>;
using Params_vector = VariableHolder<ad::mat>;
using Const_matrix = ConstantHolder;

template <class Derived>
using Expr = ad::core::ExprBase<Derived>;

struct Context {

  //TODO : use id not string for performance
  std::unordered_map<std::string, Params_scalar> params_ld;
  std::unordered_map<std::string, Params_vector> params_hd;
  std::unordered_map<std::string, Const_matrix> covariates;
};

void print_context(const Context& ctx);
*/
/*
struct Node {
  static int node_count;
  int id;

  Node();

  virtual ad::core::ExprBase* eval(const Context& ctx) const = 0;
  virtual ~Node() {}
};

/*
struct Constant : Node {
  double value;
  Constant(double v) : value(v) {}

  template <class Derived>
  Expr<Derived>& (const Context& ctx) const override;
};
*/
/*


struct Variable : Node {
  std::string name;
  Variable(const std::string& n) : name(n) {}

  template <class Derived>
  Expr<Derived>& eval(const Context& ctx);
};



struct UnaryOperator : Node {
    Node* child;

    UnaryOperator(Node* c) : child(c) {}
    ~UnaryOperator() {
        delete child;
    }

};


struct BinaryOperator : Node {
    Node* left;
    Node* right;

    BinaryOperator(Node* l, Node* r) : left(l), right(r) {}
    ~BinaryOperator() {
        delete left;
        delete right;
    }

};


//=============== Operators =====================//
struct Add : BinaryOperator {
  Add(Node* l, Node* r) : BinaryOperator(l,r) {}
  Eigen::VectorXd eval(const Context& ctx) const override;
};

struct Sub : BinaryOperator {
  Sub(Node* l, Node* r) : BinaryOperator(l, r) {}
  Eigen::VectorXd eval(const Context& ctx) const override;
};

struct Neg : UnaryOperator {
  Neg(Node* c) : UnaryOperator(c) {}
  Eigen::VectorXd eval(const Context& ctx) const override;
};

struct Mul : BinaryOperator {
  Mul(Node* l, Node* r) : BinaryOperator(l, r) {}
  Eigen::VectorXd eval(const Context& ctx) const override;
};

struct Div : BinaryOperator {
  Div(Node* l, Node* r) : BinaryOperator(l, r) {}
  Eigen::VectorXd eval(const Context& ctx) const override;
};


//=============== Functions =====================//
struct Exp : UnaryOperator {
  Exp(Node* c) : UnaryOperator(c) {}
  Eigen::VectorXd eval(const Context& ctx) const override;
};

struct Log : UnaryOperator {
  Log(Node* c) : UnaryOperator(c) {}
  Eigen::VectorXd eval(const Context& ctx) const override;
};





// struct Pow : Node {
//   Node* base;
//   int power;

//   Pow(Node* b, Eigen::VectorXd p) : base(b), power(p) {}

//   double eval(const Context& ctx) const override {
//     Eigen::VectorXd base_val = base->eval(ctx);

//     //console << base_val << "(" << base->id << ") ^ ";
//     //console << power << std::endl;

//     return Eigen::pow(base_val, power);
//   }
// };




using UnaryBuilder = std::function<Node* (Node*)>;
using BinaryBuilder = std::function<Node* (Node*, Node*)>;

extern std::unordered_map<std::string, UnaryBuilder> unary_ops;
extern std::unordered_map<std::string, BinaryBuilder> binary_ops;

*/

#endif // AST_H
