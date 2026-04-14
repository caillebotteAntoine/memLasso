#pragma once
#ifndef UTILS_H
#define UTILS_H

#include<memory> // unique_ptr

#include <iostream>
#define console std::cout

#include <random>

#include <autodiff/forward/real/eigen.hpp>

#define M_PI 3.14159265358979323846

template<typename T>
void print(const std::string& name, const T& x);
void print(const std::string& name, const autodiff::real& x);
void print(const std::string& name, const autodiff::MatrixXreal& x);
void print(const std::string& name, const autodiff::VectorXreal& x);
void print(const std::string& name, const Eigen::MatrixXd& x);
void print(const std::string& name, const Eigen::VectorXd& x);
void print(const std::string& name, const Eigen::Map<Eigen::VectorXd>& x);

bool isinf(const autodiff::VectorXreal& x);
bool isnan(const autodiff::VectorXreal& x);



class RandomGenerator
{
public:
    static Eigen::VectorXd Gaussian(Eigen::Index size) {
        auto& gen = get_engine();
        std::normal_distribution<double> dist(0.0, 1.0);
        return Eigen::VectorXd::NullaryExpr(size, [&]() { return dist(gen); });
    }
    static Eigen::VectorXd Gaussian(Eigen::Index size, double mean, double var) {
		return Gaussian(size) * std::sqrt(var) + Eigen::VectorXd::Constant(size, mean);
    }

    static Eigen::VectorXd Uniform(Eigen::Index size, double min = 0.0, double max = 1.0) {
        auto& gen = get_engine();
        std::uniform_real_distribution<double> dist(min, max);
        return Eigen::VectorXd::NullaryExpr(size, [&]() { return dist(gen); });
    }

private:
    static std::mt19937& get_engine() {
        // thread_local in case of multi-threaded usage
        thread_local std::random_device rd;
        thread_local std::mt19937 gen(rd());
        return gen;
    }
};


#endif // UTILS_H