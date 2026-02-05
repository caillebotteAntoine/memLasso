
#include "ast.hpp"


/*
void print_context(const Context& ctx)
{
    console << "Parameters:" << std::endl;
    for (const auto& p : ctx.params) {
        console << "  " << p.first << " : " << p.second.transpose() << std::endl;
    }
    console << "Data (" << ctx.size << "):" << std::endl;
    for (const auto& d : ctx.data) {
        console << "  " << d.first << " : " << d.second.transpose() << std::endl;
    }
}*/

int Node::node_count = 0;

Node::Node() : id(node_count++) {}


/*
VectorXreal Constant::eval(const Context& ctx) const {

    // console << value << "(" << id << ")" << std::endl;

    return VectorXreal::Constant(ctx.size, value);
}
*/

template <class Derived>
VectorXreal Variable::eval(const Context& ctx) {
    // TODO : remove check for performance
    /*
    if (ctx.params_ld.count(name))
        return ctx.params_ld.at(name).v();

    if (ctx.params_mat.count(name))
        return ctx.params_mat.at(name).v();

    if (ctx.params_hd.count(name))
        return ctx.params_hd.at(name).v();
    */

    throw std::runtime_error("Unknown variable: " + name);
}


VectorXreal Add::eval(const Context& ctx) const  {
    VectorXreal left_val = left->eval(ctx);
    VectorXreal right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") + ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;

    return left_val + right_val;
}


VectorXreal Sub::eval(const Context& ctx) const  {
    VectorXreal left_val = left->eval(ctx);
    VectorXreal right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") - ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;

    return left_val - right_val;
}


VectorXreal Neg::eval(const Context& ctx) const  {
    VectorXreal child_val = child->eval(ctx);
    return -child_val;
}


VectorXreal Mul::eval(const Context& ctx) const  {
    VectorXreal left_val = left->eval(ctx);
    VectorXreal right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") * ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;

    auto output = left_val.array() * right_val.array();// Hadamard
    return output.matrix();
}


VectorXreal Div::eval(const Context& ctx) const  {
    VectorXreal left_val = left->eval(ctx);
    VectorXreal right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") / ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;
    auto output = left_val.array() / right_val.array();
    return output.matrix();
}



VectorXreal Exp::eval(const Context& ctx) const  {
    VectorXreal child_val = child->eval(ctx);

    auto output = child_val.array().exp();
    return output.matrix();
}



VectorXreal Log::eval(const Context& ctx) const  {
    VectorXreal child_val = child->eval(ctx);

    auto output = child_val.array().log();
    return output.matrix();
}

extern std::unordered_map<std::string, UnaryBuilder> unary_ops = {
  {"exp", [](Node* a) { return new Exp(a); }},
  {"log", [](Node* a) { return new Log(a); }},
  {"neg", [](Node* a) { return new Neg(a); }}
};

extern std::unordered_map<std::string, BinaryBuilder> binary_ops = {
  {"+", [](Node* a, Node* b) { return new Add(a,b); }},
  {"-", [](Node* a, Node* b) { return new Sub(a,b); }},
  {"*", [](Node* a, Node* b) { return new Mul(a,b); }},
  {"/", [](Node* a, Node* b) { return new Div(a,b); }}
};

