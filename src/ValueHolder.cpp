#include "ValueHolder.hpp"

using realvec = autodiff::VectorXreal;


std::vector<std::vector<int>>
build_index_by_id(const std::vector<int>& id)
{
	const int n = id.back() + 1;
	std::vector<std::vector<int>> index(n);

	for (int k = 0; k < id.size(); ++k) {
		//console << id[k] << " ";
		index[id[k]].push_back(k);
	}

	//console << "index by id:" << std::endl;
	//for( int k = 0; k < index.size() ; ++k) {
		//console << "id[" << k << "] = ";

		//for (int i = 0; i < index[k].size(); ++i)
			//console << index[k][i] << " ";

		//console << std::endl;
	//}
	//console << "===========================" << std::endl;

	return index;
}


ConstantHolder<Eigen::VectorXd>::ConstantHolder(
	//Eigen::VectorXd& value,
	Eigen::VectorXd& d,
	const std::vector<int>& mapping)
	:
	//ValueHolder(),
	row_map(mapping)
{
	//console << std::endl << "mapping" << std::endl;

	auto index = build_index_by_id(mapping);
	data.resize(0);

	for (size_t i = 0; i < index.size(); ++i) {
		size_t ni = index[i].size();
		data.push_back(Eigen::VectorXd(ni));

		for (int j = 0; j < ni; ++j) {
			int k = index[i][j];
			data[i](j) = d(k);
		}
		//console << i << " = " << data[i].transpose() << std::endl;
	}
	//console << std::endl;

	next(0);
}