#pragma once
#ifndef VHOLDER_H
#define VHOLDER_H
/*
//#define rstudio

#ifdef rstudio

#include <Rcpp.h>
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#define console Rcpp::Rcout;

#else

#include <iostream>
//#include <Eigen/Dense>
#include <fastad>
#define console std::cout

#endif // rstudio

#include <vector>

*/

//struct ValueHolder {
//	ad::core::ConstantView<double, ad::mat> view;
//
//	ValueHolder(const double* begin,
//				size_t rows,
//				size_t cols) 
//		: view(begin, rows, cols) 
//	{};
//
//	void set_view(const double* begin,
//				  size_t rows,
//				  size_t cols) 
//	{
//		view = ad::core::ConstantView<double, ad::mat>(
//			begin, rows, cols
//		);
//
//	}
//
//	virtual ~ValueHolder() {};
//
//	virtual void next(const int i) = 0;
//
//};

/*
//template<class ValueType>
class ConstantHolder {//:  ValueHolder {
	private:
		Eigen::MatrixXd data;
		Eigen::MatrixXd buffer;
		std::vector<int> row_map;
		ad::core::ConstantView<double, ad::mat> view;

	public :
		ConstantHolder(Eigen::MatrixXd& d,
					   const std::vector<int>& mapping)
			: 
			data(d), buffer(d.row(0)),
			row_map(mapping),
			view(buffer.data(), 1, buffer.cols())
		{
		}

		void next(const int i) {
			assert(i >= 0 && i < row_map.size());
			int data_row = row_map[i];
			assert(data_row >= 0 && data_row < data.rows());
			buffer = data.row(data_row);
		}

		const ad::core::ConstantView<double, ad::mat>& v() const {
			return view;
		}

};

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