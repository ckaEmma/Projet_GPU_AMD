#ifndef COPY2D_H 
#define COPY2D_H

void copy2d_cpu(float* src_matrix, float* dst_matrix, size_t M, size_t N);

void copy2d_hip(float* src_matrix, float* dst_matrix, size_t M, size_t N);


#endif

