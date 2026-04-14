#include "ModelBuilder.hpp"




void ModelBuilder::AddData(
	const std::string name,
	Eigen::MatrixXd& x
) {
	data.emplace(name, ConstantHolder(x));
	console << "Added data: " << name << std::endl;
}

void ModelBuilder::AddData(
	const std::string name,
	Eigen::VectorXd& x
) {
	//TODO check if name is not allready used
	data.emplace(name, ConstantHolder(x, _mapping));
	console << "Added data: " << name << std::endl;
}

void ModelBuilder::AddIndividualParameter(
	const std::string name,
	Eigen::VectorXd& x
) {
	//ModelBuilder.emplace(name, std::make_unique<IndividualParameters>(this, 1.0, mapping));
	//ind_parameters.push_back(name);
	individuals_parameters.emplace(name, x);
	console << "Added individual parameter: " << name << std::endl;
}


void ModelBuilder::AddParameter(ParameterType type, std::string name, size_t nrow, size_t ncol) {

	_parameter_map.emplace(name, ParameterPosition(type, offset, nrow, ncol));

	console << "Added parameter " << name << " at " << offset << " of size ";
	if (type == ParameterType::COV) { 
		// For cov matrices, we only store the upper triangular part
		offset += nrow * (nrow + 1) / 2; 
		console << nrow * (nrow + 1) / 2 << std::endl;
	}
	else {
		offset += nrow * (ncol > 0 ? ncol : 1);
		console << nrow * (ncol > 0 ? ncol : 1) << std::endl;
	}
}

Model* ModelBuilder::Build(autodiff::VectorXreal theta_0, Node* root) {
	return new Model(
		theta_0,
		root,
		data,
		individuals_parameters,
		_parameter_map,
		_mapping
	);
}


void ModelBuilder::CheckParameterMap(const autodiff::VectorXreal& theta) const {
	ParameterView<autodiff::real> pview(theta, _parameter_map);

	console << "Checking parameter map with theta:" << theta.transpose() << std::endl;

	for (auto& pair : _parameter_map) {
		console << "Parameter '" << pair.first << "':";

		ParameterType type = pair.second.type;
		switch (type) {
		case ParameterType::SCALAR:
			console << pview.scalar(pair.first);
			break;
		case ParameterType::VECTOR:
			console << pview.vector(pair.first);
			break;
		case ParameterType::MATRIX:
			console << "\n" << pview.matrix(pair.first);
			break;
		case ParameterType::COV:
			console << "\n" << pview.cov(pair.first);
			break;
		case ParameterType::UPPER_TRIANGULAR:
			console << "\n" << pview.upper_triangular(pair.first);
			break;
		default:
			throw std::runtime_error("Unknown parameter type for parameter '" + pair.first + "'.");
		}

		console << std::endl;
	}
}