#include "utils.hpp"

template<typename T>
void print(const std::string& name, const T& x)
{
	console << name << " = " << x << std::endl;
}
void print(const std::string& name, const autodiff::real& x)
{
	console << name << " =" << x << std::endl;
}
void print(const std::string& name, const autodiff::MatrixXreal& x)
{
	console << name << " =\n" << x << std::endl;
}
void print(const std::string& name, const autodiff::VectorXreal& x)
{
	console << name << ".T = " << x.transpose() << std::endl;
}

void print(const std::string& name, const Eigen::MatrixXd& x)
{
	console << name << " =\n" << x << std::endl;
}
void print(const std::string& name, const  Eigen::VectorXd& x)
{
	console << name << ".T = " << x.transpose() << std::endl;
}

