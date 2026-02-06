#pragma once
#ifndef VHOLDER_H
#define VHOLDER_H

#include "utils.hpp"

std::vector<std::vector<int>>
build_index_by_id(const std::vector<int>& id);

using realvec = autodiff::VectorXreal;

class ValueHolder {
protected:
	Eigen::VectorXd buffer;

public:
	ValueHolder() : buffer(0) {};
	virtual ~ValueHolder() {};

	virtual void next(const int i) = 0;
	const Eigen::VectorXd& view() const { return buffer; }

};



// Specializations for constant values
template<class ValueType>
class ConstantHolder : public ValueHolder {};

template<>
class ConstantHolder<Eigen::VectorXd> : public ValueHolder {
private:
	std::vector <Eigen::VectorXd> data;
	std::vector<int> row_map;

public:
	ConstantHolder(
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
		Eigen::MatrixXd& d)
		:
		data(d)
	{
		next(0);
	}

	void next(const int i) override {
		assert(i >= 0 && i < data.rows());
		buffer = data.row(i);
	}

};


#endif // VHOLDER_H