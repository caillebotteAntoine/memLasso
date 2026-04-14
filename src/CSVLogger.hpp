#pragma once
#ifndef CSV_LOGGER_H
#define CSV_LOGGER_H

#include "utils.hpp"
#include <fstream>

template<typename T>
class CSVLogger {
private:
    std::ofstream file;
    size_t iteration;

    std::vector<T> buffer;
    const size_t buffer_size = 10; //TODO : ajust this size based on memory used for data
    Eigen::Index data_size;

public:
    CSVLogger() : iteration(0), data_size(0) {};
    
    void open( const std::string& filename,
              size_t data_size)
    {
        if (file.is_open()) {
            file.close();
        }
		file = std::ofstream(filename);

        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file: " + filename);
        }
        
        this->data_size = data_size;
        file << "iteration";
        for (size_t i = 0; i < data_size; ++i) {
            file << ";" << i;
        }
        
        file << "\n";
        file.flush();
    }
    
    ~CSVLogger() {
        if (file.is_open()) {
            file.close();
        }
    }

    // Disable copy 
    CSVLogger(const CSVLogger&) = delete;
    CSVLogger& operator=(const CSVLogger&) = delete;

    CSVLogger(CSVLogger&& other) noexcept : 
        file(std::move(other.file)), 
        iteration(other.iteration)
    {}

    
    void log(const T& data)
    {
        assert(data.size() == data_size);

        file << iteration++;
        
        for (int i = 0; i < data.size(); ++i) {
            file << ";" << data[i];
        }
        
        file << "\n";
        file.flush();
    }


    void log_buffered(const T& data) {
		buffer.push_back(data);
        
        if (buffer.size() >= buffer_size) {
            for (auto& buffed_data : buffer) {
                log(buffed_data);
            }
            buffer.clear();
        }
    }

};

#endif // CSV_LOGGER_H