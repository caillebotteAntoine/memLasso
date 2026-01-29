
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
}


Node::Node() : id(node_count++) {}

int Node::node_count = 0;

Eigen::VectorXd Constant::eval(const Context& ctx) const {

    // console << value << "(" << id << ")" << std::endl;

    return Eigen::VectorXd::Constant(ctx.size, value);
}

Eigen::VectorXd Variable::eval(const Context& ctx) const {
    // TODO : remove check for performance
    if (ctx.params.count(name))
        return ctx.params.at(name);
    if (ctx.data.count(name))
        return ctx.data.at(name);
    throw std::runtime_error("Unknown variable: " + name);
}


Eigen::VectorXd Add::eval(const Context& ctx) const  {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") + ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;

    return left_val + right_val;
}


Eigen::VectorXd Sub::eval(const Context& ctx) const  {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") - ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;

    return left_val - right_val;
}


Eigen::VectorXd Neg::eval(const Context& ctx) const  {
    Eigen::VectorXd child_val = child->eval(ctx);
    return -child_val;
}


Eigen::VectorXd Mul::eval(const Context& ctx) const  {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") * ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;

    auto output = left_val.array() * right_val.array();// Hadamard
    return output.matrix();
}


Eigen::VectorXd Div::eval(const Context& ctx) const  {
    Eigen::VectorXd left_val = left->eval(ctx);
    Eigen::VectorXd right_val = right->eval(ctx);

    // console << left_val.transpose() << "(" << left->id << ") / ";
    // console << right_val.transpose() << "(" << right->id << ")" << std::endl;
    auto output = left_val.array() / right_val.array();
    return output.matrix();
}



Eigen::VectorXd Exp::eval(const Context& ctx) const  {
    Eigen::VectorXd child_val = child->eval(ctx);

    auto output = child_val.array().exp();
    return output.matrix();
}



Eigen::VectorXd Log::eval(const Context& ctx) const  {
    Eigen::VectorXd child_val = child->eval(ctx);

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

*/