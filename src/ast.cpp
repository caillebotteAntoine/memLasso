
#include "ast.hpp"

using autodiff::VectorXreal;

int Node::node_count = 0;

Node::Node() : id(node_count++) {}

//#define NODE_VERBATIM


VectorXreal Constant::eval(const map_value_holder& data) const {

    // console << value << "(" << id << ")" << std::endl;

    size_t size = data.begin()->second->view_on_i().size();
    return VectorXreal::Constant(size, value);
}


VectorXreal Variable::eval(const map_value_holder& data) const {
    // TODO : remove check for performance
    if (data.count(name)){
        #ifdef NODE_VERBATIM
        print(name, data.at(name)->view_on_i());
        #endif // NODE_VERBATIM

        return data.at(name)->view_on_i();
    }
    throw std::runtime_error("Unknown variable: " + name);
}


VectorXreal Add::eval(const map_value_holder& data) const  {
    VectorXreal left_val = left->eval(data);
    VectorXreal right_val = right->eval(data);

    #ifdef NODE_VERBATIM
    console << left_val.transpose() << "(" << left->id << ") + ";
    console << right_val.transpose() << "(" << right->id << ")" << std::endl;
    #endif // NODE_VERBATIM

    return left_val + right_val;
}


VectorXreal Sub::eval(const map_value_holder& data) const  {
    VectorXreal left_val = left->eval(data);
    VectorXreal right_val = right->eval(data);

    #ifdef NODE_VERBATIM
    console << left_val.transpose() << "(" << left->id << ") - ";
    console << right_val.transpose() << "(" << right->id << ")" << std::endl;
    #endif // NODE_VERBATIM

    return left_val - right_val;
}


VectorXreal Neg::eval(const map_value_holder& data) const  {
    VectorXreal child_val = child->eval(data);
    return -child_val;
}


VectorXreal Mul::eval(const map_value_holder& data) const  {
    VectorXreal left_val = left->eval(data);
    VectorXreal right_val = right->eval(data);

    #ifdef NODE_VERBATIM
    console << left_val.transpose() << "(" << left->id << ") * ";
    console << right_val.transpose() << "(" << right->id << ")" << std::endl;
    #endif // NODE_VERBATIM

    auto output = left_val.array() * right_val.array();// Hadamard
    return output.matrix();
}


VectorXreal Div::eval(const map_value_holder& data) const  {
    VectorXreal left_val = left->eval(data);
    VectorXreal right_val = right->eval(data);

    #ifdef NODE_VERBATIM
    console << left_val.transpose() << "(" << left->id << ") / ";
    console << right_val.transpose() << "(" << right->id << ")" << std::endl;
    #endif // NODE_VERBATIM

    auto output = left_val.array() / right_val.array();
    return output.matrix();
}



VectorXreal Exp::eval(const map_value_holder& data) const  {
    VectorXreal child_val = child->eval(data);

    auto output = child_val.array().exp();
    return output.matrix();
}



VectorXreal Log::eval(const map_value_holder& data) const  {
    VectorXreal child_val = child->eval(data);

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

