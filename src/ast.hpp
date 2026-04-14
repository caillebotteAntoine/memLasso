// ast.hpp
#pragma once
#ifndef AST_H
#define AST_H

#include "utils.hpp"
#include "ValueHolder.hpp"


#define map_value_holder std::unordered_map<std::string, std::unique_ptr<ValueHolder>>


struct Node {
  static int node_count;
  int id;

  Node();

  virtual autodiff::VectorXreal eval(const map_value_holder& data) const = 0;
  virtual ~Node() {}
};

struct Constant : Node {
  double value;
  Constant(double v) : value(v) {}

  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};


struct Variable : Node {
  std::string name;
  Variable(const std::string& n) : name(n) {}

  autodiff::VectorXreal eval(const map_value_holder& data) const override;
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
  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};

struct Sub : BinaryOperator {
  Sub(Node* l, Node* r) : BinaryOperator(l, r) {}
  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};

struct Neg : UnaryOperator {
  Neg(Node* c) : UnaryOperator(c) {}
  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};

struct Mul : BinaryOperator {
  Mul(Node* l, Node* r) : BinaryOperator(l, r) {}
  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};

struct Div : BinaryOperator {
  Div(Node* l, Node* r) : BinaryOperator(l, r) {}
  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};


//=============== Functions =====================//
struct Exp : UnaryOperator {
  Exp(Node* c) : UnaryOperator(c) {}
  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};

struct Log : UnaryOperator {
  Log(Node* c) : UnaryOperator(c) {}
  autodiff::VectorXreal eval(const map_value_holder& data) const override;
};






using UnaryBuilder = std::function<Node* (Node*)>;
using BinaryBuilder = std::function<Node* (Node*, Node*)>;

extern std::unordered_map<std::string, UnaryBuilder> unary_ops;
extern std::unordered_map<std::string, BinaryBuilder> binary_ops;


#endif // AST_H
