#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <mpi.h>

float* init_rand(int num_elements) {
	float* rand_nums = (float*)malloc(num_elements * sizeof(float));
	if (rand_nums == NULL) {
		fprintf(stderr, "init_rand memory allocatio failed");
		exit(EXIT_FAILURE);
	}
	srand(time(NULL));
	for (int i = 0; i < num_elements; i++) {
		rand_nums[i] = rand() / (float)RAND_MAX;
	}

	return rand_nums;
}
//it changes nums values in the past mean implementation
//for further dev: change mean algo to MPI_redcue repository
float mean(float* nums, int num_elements) {
	float sum = 0.f;
	for (int i = 0; i < num_elements; i++) {
		sum += nums[i];
	}
	return sum;
}
//diff_squared is needed for further calculation of stddev. we should not compute stddev on each processor before adding diff_square 
float diff_squared(float* nums, float mean, int num_elements) {
	float diff_sqr = 0.f;
	for (int i = 0; i < num_elements; i++) {
		diff_sqr += (nums[i] - mean) * (nums[i] - mean);
	}
	return diff_sqr;
}

int main(int argc, int** argv) {
	if (argc != 2) {
		fprintf(stderr, "Usage: nums_per_proc\n");
		exit(EXIT_FAILURE);
	}

	MPI_Init(NULL, NULL);
	
	int root = 0;
	int world_size;
	MPI_Comm_size(MPI_COMM_WORLD, &world_size);

	int rank;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);

	int nums_per_proc = atoi(argv[1]);
	float* rand_nums = init_rand(nums_per_proc);

	float local_mean = mean(rand_nums, nums_per_proc);
	float global_mean;
	MPI_Allreduce(&local_mean, &global_mean, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
	global_mean /= (float)(world_size*nums_per_proc);

	float local_diff_sqr = diff_squared(rand_nums, global_mean, nums_per_proc);
	float global_diff_sqr;
	MPI_Reduce(&local_diff_sqr, &global_diff_sqr, 1, MPI_FLOAT, MPI_SUM, root, MPI_COMM_WORLD);

	if (rank == root) {
		float stddev;
		stddev = sqrtf(global_diff_sqr / (float)(world_size * nums_per_proc));
		printf("mean = %.12f, stddev = %.12f\n", global_mean, stddev);
	}

	free(rand_nums);
	MPI_Finalize();

	return 0;
}