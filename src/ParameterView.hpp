#pragma once
#ifndef PVIEW_H
#define PVIEW_H

#include <map>

#include "utils.hpp"

#include <autodiff/forward/real/eigen.hpp>
using namespace autodiff;

enum ParameterType { SCALAR, VECTOR, MATRIX, COV, UPPER_TRIANGULAR };

struct ParameterPosition {
    ParameterType type;
    size_t offset;
    size_t nrow;
    size_t ncol;

    ParameterPosition(ParameterType type, size_t offset, size_t nrow = 0, size_t ncol = 0) :
		type(type),
        offset(offset),
        nrow(nrow), ncol(ncol) {}
};

template<typename T>
T Softplus(T x) {
    return autodiff::detail::log( 1.0 + ::detail::exp(x));
}


template<typename T>
Eigen::Matrix<T, Eigen::Dynamic, 1>
InitializeTheta(const std::map<std::string, ParameterPosition>& parameter_map)
{
    size_t total_size = 0;
    for (const auto& [name, pos] : parameter_map) {
        size_t param_size = 0;
        switch (pos.type) {
        case ParameterType::SCALAR:
            param_size = 1;
            break;
        case ParameterType::VECTOR:
            param_size = pos.nrow;
            break;
        case ParameterType::MATRIX:
            param_size = pos.nrow * pos.ncol;
            break;
        case ParameterType::COV:
            param_size = pos.nrow + (pos.nrow * (pos.nrow - 1)) / 2;
            break;
        case ParameterType::UPPER_TRIANGULAR:
            param_size = pos.nrow + (pos.nrow * (pos.nrow - 1)) / 2;
            break;
        }
        total_size = std::max(total_size, pos.offset + param_size);
    }

    Eigen::Matrix<T, Eigen::Dynamic, 1> theta(total_size);
    theta.setZero();

    for (const auto& [name, pos] : parameter_map) {
        size_t offset = pos.offset;

        switch (pos.type) {
        case ParameterType::SCALAR:
            theta(offset) = T(2.0);
            break;

        case ParameterType::VECTOR:
            for (size_t i = 0; i < pos.nrow; ++i) {
                theta(offset + i) = T(2.0);
            }
            break;

        case ParameterType::MATRIX:
            if (pos.nrow == pos.ncol) {
                for (size_t i = 0; i < pos.nrow; ++i) {
                    theta(offset + i * pos.ncol + i) = T(2.0);
                }
            }
            break;

        case ParameterType::COV:
            for (size_t i = 0; i < pos.nrow; ++i) {
                theta(offset++) = T(2.0);// T(std::log(std::exp(1.0) - 1.0)); //Softplus^-1
            }
            for (size_t i = 0; i < pos.nrow; ++i) {
                for (size_t j = i + 1; j < pos.nrow; ++j) {
                    theta(offset++) = T(0.0);
                }
            }
            break;

        case ParameterType::UPPER_TRIANGULAR:
            for (size_t i = 0; i < pos.nrow; ++i) {
                theta(offset++) = T(0.0);
            }
            for (size_t i = 0; i < pos.nrow; ++i) {
                for (size_t j = i + 1; j < pos.nrow; ++j) {
                    theta(offset++) = T(0.0);
                }
            }
            break;
        }
    }

    return theta;
}

template <typename T>
struct ParameterView {

    const Eigen::Matrix<T, Eigen::Dynamic, 1>& _theta;
    const std::map<std::string, ParameterPosition>& _parameter_map;

    ParameterView(
        const Eigen::Matrix<T, Eigen::Dynamic, 1>& theta,
        const std::map<std::string, ParameterPosition>& parameter_map
    ) :
        _theta(theta),
        _parameter_map(parameter_map)
    {
    }

    void CheckParemeterArg(ParameterType type, std::string parameter_name)
    {
		if (!_parameter_map.count(parameter_name))
        {
            throw std::runtime_error("Parameter '" + parameter_name + "' not found in the parameter map."); 
        } 
        if (_parameter_map.at(parameter_name).type != type) 
        { 
            throw std::runtime_error("Parameter '" + parameter_name + "' is not of type " + std::to_string(type) + "."); 
        }
    }


    T scalar(std::string parameter_name) {
		CheckParemeterArg(ParameterType::SCALAR, parameter_name);
        return _theta(_parameter_map.at(parameter_name).offset);
    }

    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>
    vector(std::string parameter_name) {
		CheckParemeterArg(ParameterType::VECTOR, parameter_name);

        const ParameterPosition& para_info = _parameter_map.at(parameter_name);

        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>> v(
            _theta.data() + para_info.offset, 
            para_info.nrow
        );
        return v;
    }

    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>
    matrix(std::string parameter_name) {
		CheckParemeterArg(ParameterType::MATRIX, parameter_name);

        const ParameterPosition& para_info = _parameter_map.at(parameter_name);

        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> M(
            _theta.data() + para_info.offset,
            para_info.nrow,
            para_info.ncol
        );
        return M;
    }

    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>
    cov(std::string parameter_name) {
		CheckParemeterArg(ParameterType::COV, parameter_name);

        const ParameterPosition& para_info = _parameter_map.at(parameter_name);
        size_t n = para_info.nrow;
		size_t offset = para_info.offset;

        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> C(n, n);
        C.setZero();

        for (size_t i = 0; i < n; ++i) {
            C(i, i) = Softplus(_theta(offset++));
        }

        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                C(i, j) = _theta(offset);
                C(j, i) = _theta(offset++);
            }
        }
        return C;
    }

    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>
    upper_triangular(std::string parameter_name) {
		CheckParemeterArg(ParameterType::UPPER_TRIANGULAR, parameter_name);

        const ParameterPosition& para_info = _parameter_map.at(parameter_name);
        size_t n = para_info.nrow;
        size_t offset = para_info.offset;

        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> L(n, n);
        L.setZero();

        for (size_t i = 0; i < n; ++i) {
            L(i, i) = autodiff::detail::exp(_theta(offset++));
        }

        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                L(i, j) = _theta(offset++);
            }
        }

        return L;
    }
};

#endif // PVIEW_H