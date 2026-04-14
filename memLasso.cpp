// C++ includes
#include <memory>
#include "src/utils.hpp"

using namespace autodiff;

#include "src/examples.hpp"
#include "src/grad_examples.hpp"
#include "src/ParameterView.hpp"

#include "src/IndividualParameters.hpp"

#include "src/ModelBuilder.hpp"

#include "src/algorithm.hpp"




int main() {
	//ad_example_1();
	//ad_example_2();
	//ad_example_3();
	//ad_example_4();
	//ad_example_5();
	//eigen_map_buffer();
	//example_gradient1();

	// ======================================================= //
	Eigen::VectorXd y;
	Eigen::MatrixXd X;
	Eigen::VectorXd time;
	std::vector<int> J_mapping;
	std::vector<int> N_mapping;
	gen_data(y, J_mapping, N_mapping, X, time);

	Node* node_a = new Variable("a"); // 2
	Node* node_b = new Variable("b"); // 1
	Node* node_time = new Variable("time"); // 0 1 2 3 4
	Node* node_mul = new Mul(node_b, node_time); //  0 1 2 3 4
	Node* node_add = new Add(node_a, node_mul); //  2 3 4 5 6
	Node* root = node_add;

	auto index = build_index_by_id(N_mapping);
	size_t N = index.size();

	ModelBuilder builder(index);

	builder.AddParameter(ParameterType::VECTOR, "mean", 2);
	builder.AddParameter(ParameterType::COV, "cov", 2, 2);
	builder.AddParameter(ParameterType::SCALAR, "var_residuals", 1);
	
	Eigen::VectorXd a = Eigen::VectorXd::Constant(N, 2.0);
	builder.AddIndividualParameter("a", a);
	Eigen::VectorXd b = Eigen::VectorXd::Constant(N, 1.0);
	builder.AddIndividualParameter("b", b);

	builder.AddData("X", X);
	builder.AddData("y", y);
	builder.AddData("time", time); 


	auto theta = builder.InitializeTheta();
	builder.CheckParameterMap(theta);

	Model* model = builder.Build(theta, root);
	GradientDescent GD(model);
	GD.Run();
	

	return 0;

}