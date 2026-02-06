#pragma once
#ifndef UTILS_H
#define UTILS_H


#include <iostream>
#define console std::cout

#include <autodiff/forward/real/eigen.hpp>

#define M_PI 3.14159265358979323846


template<typename T>
void print(const std::string& name, const T& x)
{
	console << name << " = " << x << std::endl;
}
void print(const std::string& name, const autodiff::MatrixXreal& x)
{
	console << name << " =\n" << x << std::endl;
}
void print(const std::string& name, const autodiff::VectorXreal& x)
{
	console << name << ".T = " << x.transpose() << std::endl;
}



#endif // UTILS_H