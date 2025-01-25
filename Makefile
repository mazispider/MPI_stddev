MPICC_COMPILER = mpicc
all:
	$(MPICC_COMPILER) main.c -o MPI_stddev -lm
clean:
	rm -f MPI_stddev
