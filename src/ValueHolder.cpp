#include "ValueHolder.hpp"

using realvec = autodiff::VectorXreal;

std::vector<std::vector<int>>
build_index_by_id(const std::vector<int>& id)
{
	const int n = id.back() + 1;
	std::vector<std::vector<int>> index(n);

	for (size_t k = 0; k < id.size(); ++k) {
		index[id[k]].push_back(k);
	}

	return index;
}

ConstantHolder::ConstantHolder(
	Eigen::VectorXd& d,
	std::vector<std::vector<int>>& mapping)
{
	data.resize(0);
	for (size_t i = 0; i < mapping.size(); ++i) {
		size_t ni = mapping[i].size();
		data.push_back(Eigen::VectorXd(ni));

		for (size_t j = 0; j < ni; ++j) {
			size_t k = mapping[i][j];
			data[i](j) = d(k);
		}
	}
	next(0);
}

ConstantHolder::ConstantHolder(Eigen::MatrixXd& d)
{
	data.resize(0);
	for (Eigen::Index i = 0; i < d.rows(); ++i) {
		data.push_back(d.row(i));
	}
	next(0);
}