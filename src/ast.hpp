// ast.hpp
#pragma once
#ifndef AST_H
#define AST_H

#include <autodiff/forward/real/eigen.hpp>

#include "ValueHolder.hpp"

#include <functional>
#include <unordered_map>
#include <string>

#define console std::cout
using autodiff::VectorXreal ;



struct Context {

  //TODO : use id not string for performance
    std::unordered_map<std::string, autodiff::real> params_ld;
    std::unordered_map<std::string, autodiff::MatrixXreal> params_mat;
    std::unordered_map<std::string, VectorXreal > params_hd;

    std::unordered_map<std::string, std::unique_ptr<ValueHolder>> holder;
};

/*
void print_context(const Context& ctx);
*/

struct Node {
  static int node_count;
  int id;

  Node();

  virtual VectorXreal eval(const Context& ctx) const = 0;
  virtual ~Node() {}
};

//struct Constant : Node {
//  double value;
//  Constant(double v) : value(v) {}
//
//  template <class Derived>
//  Expr<Derived>& (const Context& ctx) const override;
//};


struct Variable : Node {
  std::string name;
  Variable(const std::string& n) : name(n) {}

  template <class Derived>
  VectorXreal eval(const Context& ctx);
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
  VectorXreal eval(const Context& ctx) const override;
};

struct Sub : BinaryOperator {
  Sub(Node* l, Node* r) : BinaryOperator(l, r) {}
  VectorXreal eval(const Context& ctx) const override;
};

struct Neg : UnaryOperator {
  Neg(Node* c) : UnaryOperator(c) {}
  VectorXreal eval(const Context& ctx) const override;
};

struct Mul : BinaryOperator {
  Mul(Node* l, Node* r) : BinaryOperator(l, r) {}
  VectorXreal eval(const Context& ctx) const override;
};

struct Div : BinaryOperator {
  Div(Node* l, Node* r) : BinaryOperator(l, r) {}
  VectorXreal eval(const Context& ctx) const override;
};


//=============== Functions =====================//
struct Exp : UnaryOperator {
  Exp(Node* c) : UnaryOperator(c) {}
  VectorXreal eval(const Context& ctx) const override;
};

struct Log : UnaryOperator {
  Log(Node* c) : UnaryOperator(c) {}
  VectorXreal eval(const Context& ctx) const override;
};






using UnaryBuilder = std::function<Node* (Node*)>;
using BinaryBuilder = std::function<Node* (Node*, Node*)>;

extern std::unordered_map<std::string, UnaryBuilder> unary_ops;
extern std::unordered_map<std::string, BinaryBuilder> binary_ops;


#endif // AST_H
