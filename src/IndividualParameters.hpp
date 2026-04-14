#pragma once
#ifndef IPARAMETERS_H
#define IPARAMETERS_H

#include "utils.hpp"
#include "ValueHolder.hpp"

class IndividualParameters : public ValueHolder {
private:
    Eigen::Map<Eigen::VectorXd> value;
    std::vector <Eigen::Index> sizes;

public:
    IndividualParameters(
	    double* x,
        std::vector<std::vector<int>>& individual_mapping
    ) :
        value(x, individual_mapping.size())
    {
        for (size_t i = 0; i < individual_mapping.size(); ++i) {
            Eigen::Index ni = individual_mapping[i].size();
            sizes.push_back(ni);
        }
        next(0);
    }

    ~IndividualParameters() {};

    void next(const size_t i) override {
        assert(i < sizes.size());
        buffer = Eigen::VectorXd::Constant(sizes[i], value[i]);
    }

    void Simulate();

};

#endif // IPARAMETERS_H