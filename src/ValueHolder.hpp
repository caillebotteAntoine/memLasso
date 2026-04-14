#pragma once
#ifndef VHOLDER_H
#define VHOLDER_H

#include "utils.hpp"

std::vector<std::vector<int>>
build_index_by_id(const std::vector<int>& id);


class ValueHolder {
protected:
	Eigen::VectorXd buffer;

public:
	//default
	ValueHolder() : buffer(0) {};
	// copy constructor
	ValueHolder(const ValueHolder& other) : buffer(other.buffer) {};
	// move constructor
	ValueHolder(ValueHolder&& other) noexcept
		: buffer(std::move(other.buffer)) 
	{};
	// copy assignment operator
	ValueHolder& operator=(const ValueHolder& other) {
		if (this != &other) {
			buffer = other.buffer;
		}
		return *this;
	};
	// move assignment operator
	ValueHolder& operator=(ValueHolder&& other) noexcept {
		if (this != &other) {
			buffer = std::move(other.buffer);
		}
		return *this;
	};

	virtual ~ValueHolder() {};

	virtual void next(const size_t i) = 0;
	const Eigen::VectorXd& view_on_i() const { return buffer; }
};

class ConstantHolder : public ValueHolder {
private:
	std::vector<Eigen::VectorXd> data;

public:
	// default
	
	// copy constructor
	ConstantHolder(const ConstantHolder& other) : 
		ValueHolder(other), 
		data(other.data) 
	{};
	// move constructor
	ConstantHolder(ConstantHolder&& other) noexcept
		: ValueHolder(std::move(other)),
		  data(std::move(other.data)) 
	{};
	// copy assignment operator
	ConstantHolder& operator=(const ConstantHolder& other) {
		if (this != &other) {
			ValueHolder::operator=(other);
			data = other.data;
		}
		return *this;
	};
	// move assignment operator
	ConstantHolder& operator=(ConstantHolder&& other) noexcept {
		if (this != &other) {
			ValueHolder::operator=(std::move(other));
			data = std::move(other.data);
		}
		return *this;
	};


	ConstantHolder(
		Eigen::VectorXd& d,
		std::vector<std::vector<int>>& mapping);

	ConstantHolder(Eigen::MatrixXd& d);

	~ConstantHolder() {};

	void next(const size_t i) override {
		assert(i < data.size());
		buffer = data[i];
	};

};

#endif // VHOLDER_H