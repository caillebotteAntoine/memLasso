#pragma once
#ifndef VHOLDER_H
#define VHOLDER_H

#define console std::cout

#include <autodiff/forward/real/eigen.hpp>


std::vector<std::vector<int>>
build_index_by_id(const std::vector<int>& id);

using realvec = autodiff::VectorXreal;

class ValueHolder {
protected:
	//Eigen::Map<Eigen::VectorXd> buffer;
	Eigen::VectorXd buffer;

public:
	ValueHolder()//Eigen::VectorXd& value)
		:
		//buffer(value.data(), value.size())
		buffer(0)
	{
	};
	virtual ~ValueHolder()
	{
	};

	virtual void next(const int i) = 0;
	const Eigen::VectorXd& view() const { return buffer; }

};

template<class ValueType>
class ConstantHolder : public ValueHolder
{	
};

template<>
class ConstantHolder<Eigen::VectorXd> : public ValueHolder {
private:
	std::vector <Eigen::VectorXd> data;
	std::vector<int> row_map;

public:
	ConstantHolder(
		//Eigen::VectorXd& value,
		Eigen::VectorXd& d,
		const std::vector<int>& mapping);

	void next(const int i) override {
		assert(i >= 0 && i < data.size());
		buffer = data[i];
	}

};


template<>
class ConstantHolder<Eigen::MatrixXd> : public ValueHolder {
private:
	Eigen::MatrixXd data;

public:
	ConstantHolder(
		//Eigen::VectorXd& value,
		Eigen::MatrixXd& d)
		:
		//ValueHolder(),
		data(d)
	{
		next(0);
	}

	void next(const int i) override {
		assert(i >= 0 && i < data.rows());
		buffer = data.row(i);
	}

};
/*

template <class ShapeType>
class VariableHolder;

template <>
class VariableHolder<ad::scl> {
	private:
		ad::VarView<double, ad::scl> view;
	public :
		VariableHolder(double* val, double* adj)
			: 
			view(val, adj)
		{
		}
		const ad::VarView<double, ad::scl>& v() const {
			return view;
		}
		
};

template <>
class VariableHolder<ad::mat> {
	private:
		ad::VarView<double, ad::mat> view;
	public:
		VariableHolder(double* val, double* adj, size_t cols)
			:
			view(val, adj, cols, 1)
		{
		}
		const ad::VarView<double, ad::mat>& v() const {
			return view;
		}

};

*/

#endif // VHOLDER_H