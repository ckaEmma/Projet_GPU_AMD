#ifndef CONV_H
#define CONV_H

void conv2d_cpu(float* src_matrix, float* filter, float* dst_matrix, size_t M, size_t N, size_t R);


void conv2d_hip(float* src_matrix, float* filter, float* dst_matrix, size_t M, size_t N, size_t R);


#endif