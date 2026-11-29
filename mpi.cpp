#include <iostream>
#include <stdio.h>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <chrono>
#include <mpi.h>

constexpr int NUM_RUNS = 3;

int matrix_sizes[] = { 256, 512, 1024, 2048, 4096 };

// sequential

void generate_system(double* A_orig, double* x_true, int n) {

	int m = n + 1;
	std::mt19937 gen(100);
	std::uniform_real_distribution<double> dist(-10.0, 10.0);

	for (int i = 0; i < n; i++) {
		x_true[i] = 1.0 + (i % 10);
	}

	for (int i = 0; i < n; i++) {
		double b = 0.0;
		for (int j = 0; j < n; j++) {
			A_orig[i * m + j] = dist(gen);
			b += A_orig[i * m + j] * x_true[j];
		}
		A_orig[i * m + n] = b;
	}
}

double residual(double* A_orig, double* x, int n) {

	int m = n + 1;
	double max_r = 0.0;

	for (int i = 0; i < n; i++) {
		double sum = 0.0;
		for (int j = 0; j < n; j++) {
			sum += A_orig[i * m + j] * x[j];
		}
		double r = fabs(sum - A_orig[i * m + n]);
		if (r > max_r) max_r = r;
	}
	return max_r;
}

double max_difference(double* x1, double* x2, int n) {

	double max_d = 0.0;

	for (int i = 0; i < n; i++) {
		double d = fabs(x1[i] - x2[i]);
		if (d > max_d) max_d = d;
	}
	return max_d;
}

void swap_rows(double* A, int m, int n, int k, int p) {

	double* row_k = &A[(size_t)k * m];
	double* row_p = &A[(size_t)p * m];

	for (int j = k; j <= n; j++) {
		double temp = row_k[j];
		row_k[j] = row_p[j];
		row_p[j] = temp;
	}
}

void eliminate_row(double* A, int m, int n, int k, int i) {

	double* row_i = &A[(size_t)i * m];
	const double* row_k = &A[(size_t)k * m];
	double factor = row_i[k] / row_k[k];

	for (int j = k; j <= n; j++) {
		row_i[j] -= factor * row_k[j];
	}
}

double gaussian_serial(double* A, double* x, int n) {

	int m = n + 1;
	double time = MPI_Wtime();

	for (int k = 0; k < n; k++) {

		int pivot_row = k;
		double max_val = fabs(A[k * m + k]);

		for (int i = k + 1; i < n; i++) {
			if (fabs(A[i * m + k]) > max_val) {
				max_val = fabs(A[i * m + k]);
				pivot_row = i;
			}
		}

		if (pivot_row != k) {
			swap_rows(A, m, n, k, pivot_row);
		}

		for (int i = k + 1; i < n; i++) {
			eliminate_row(A, m, n, k, i);
		}
	}

	for (int k = n - 1; k >= 0; k--) {
		x[k] = A[k * m + n] / A[k * m + k];
		for (int i = 0; i < k; i++) {
			A[i * m + n] -= A[i * m + k] * x[k];
		}
	}

	time = MPI_Wtime() - time;
	return time;
}

////// mpi

struct Distribution {
	int rank;
	int size;
	int rows_per;
	int interleaved;
};

int owner_of(const Distribution& d, int i) {
	return d.interleaved ? i % d.size : i / d.rows_per;
}

int local_of(const Distribution& d, int i) {
	return d.interleaved ? i / d.size : i % d.rows_per;
}

int global_of(const Distribution& d, int l) {
	return d.interleaved ? l * d.size + d.rank : d.rank * d.rows_per + l;
}

void eliminate_with_pivot(double* row_i, const double* pivot, int n, int k) {

	double factor = row_i[k] / pivot[k];

	for (int j = k; j <= n; j++) {
		row_i[j] -= factor * pivot[j];
	}
}

double gaussian_mpi(double* A, double* x, int n, int interleaved) {

	int rank, size;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);

	int m = n + 1;
	int rows_per = n / size;
	Distribution d = { rank, size, rows_per, interleaved };

	double* local_A = new double[(size_t)rows_per * m];
	double* pivot = new double[m];
	double* send_buf = nullptr;

	struct {
		double val;
		int idx;
	} local_max, global_max;

	MPI_Barrier(MPI_COMM_WORLD);
	double time = MPI_Wtime();

	if (rank == 0) {
		if (interleaved) {
			send_buf = new double[(size_t)n * m];
			for (int i = 0; i < n; i++) {
				size_t dest = ((size_t)owner_of(d, i) * rows_per + local_of(d, i)) * m;
				memcpy(&send_buf[dest], &A[(size_t)i * m], m * sizeof(double));
			}
		}
		else {
			send_buf = A;
		}
	}

	MPI_Scatter(
		send_buf,
		rows_per * m,
		MPI_DOUBLE,
		local_A,
		rows_per * m,
		MPI_DOUBLE,
		0,
		MPI_COMM_WORLD
	);

	for (int k = 0; k < n; k++) {

		local_max.val = -1.0;
		local_max.idx = k;

		for (int l = 0; l < rows_per; l++) {
			int g = global_of(d, l);
			if (g >= k && fabs(local_A[(size_t)l * m + k]) > local_max.val) {
				local_max.val = fabs(local_A[(size_t)l * m + k]);
				local_max.idx = g;
			}
		}

		MPI_Allreduce(
			&local_max,
			&global_max,
			1,
			MPI_DOUBLE_INT,
			MPI_MAXLOC,
			MPI_COMM_WORLD
		);

		int p = global_max.idx;
		int owner_k = owner_of(d, k);
		int owner_p = owner_of(d, p);

		if (p != k) {
			if (owner_k == owner_p) {
				if (rank == owner_k) {
					double* row_k = &local_A[(size_t)local_of(d, k) * m];
					double* row_p = &local_A[(size_t)local_of(d, p) * m];
					for (int j = k; j <= n; j++) {
						double temp = row_k[j];
						row_k[j] = row_p[j];
						row_p[j] = temp;
					}
				}
			}
			else if (rank == owner_k) {
				MPI_Sendrecv_replace(
					&local_A[(size_t)local_of(d, k) * m + k],
					m - k,
					MPI_DOUBLE,
					owner_p, 0,
					owner_p, 0,
					MPI_COMM_WORLD,
					MPI_STATUS_IGNORE
				);
			}
			else if (rank == owner_p) {
				MPI_Sendrecv_replace(
					&local_A[(size_t)local_of(d, p) * m + k],
					m - k,
					MPI_DOUBLE,
					owner_k, 0,
					owner_k, 0,
					MPI_COMM_WORLD,
					MPI_STATUS_IGNORE
				);
			}
		}

		if (rank == owner_k) {
			memcpy(&pivot[k], &local_A[(size_t)local_of(d, k) * m + k], (m - k) * sizeof(double));
		}

		MPI_Bcast(
			&pivot[k],
			m - k,
			MPI_DOUBLE,
			owner_k,
			MPI_COMM_WORLD
		);

		for (int l = 0; l < rows_per; l++) {
			if (global_of(d, l) > k) {
				eliminate_with_pivot(&local_A[(size_t)l * m], pivot, n, k);
			}
		}
	}

	for (int k = n - 1; k >= 0; k--) {

		int owner_k = owner_of(d, k);
		double xk = 0.0;

		if (rank == owner_k) {
			int l = local_of(d, k);
			xk = local_A[(size_t)l * m + n] / local_A[(size_t)l * m + k];
		}

		MPI_Bcast(&xk, 1, MPI_DOUBLE, owner_k, MPI_COMM_WORLD);
		x[k] = xk;

		for (int l = 0; l < rows_per; l++) {
			if (global_of(d, l) < k) {
				local_A[(size_t)l * m + n] -= local_A[(size_t)l * m + k] * xk;
			}
		}
	}

	time = MPI_Wtime() - time;

	double max_time = 0.0;
	MPI_Reduce(&time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

	if (rank == 0 && interleaved) {
		delete[] send_buf;
	}
	delete[] local_A;
	delete[] pivot;

	return max_time;
}

double gaussian_mpi_sectioned(double* A, double* x, int n) {
	return gaussian_mpi(A, x, n, 0);
}

double gaussian_mpi_interleaved(double* A, double* x, int n) {
	return gaussian_mpi(A, x, n, 1);
}

////// main

typedef double (*mpi_func)(double*, double*, int);

const char* version_names[] = { "MPI sectioned", "MPI interleaved" };
mpi_func versions[] = { gaussian_mpi_sectioned, gaussian_mpi_interleaved };

void release_other_ranks(int size) {

	int signal = 1;
	for (int r = 1; r < size; r++) {
		MPI_Send(&signal, 1, MPI_INT, r, 99, MPI_COMM_WORLD);
	}
}

void wait_for_rank0() {

	int signal = 0, done = 0;
	MPI_Request request;

	MPI_Irecv(&signal, 1, MPI_INT, 0, 99, MPI_COMM_WORLD, &request);
	while (!done) {
		MPI_Test(&request, &done, MPI_STATUS_IGNORE);
		if (!done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
}

double run_serial(double* A_orig, double* A, double* x, int n) {

	size_t bytes = (size_t)n * (n + 1) * sizeof(double);
	double total = 0.0;

	for (int r = 0; r < NUM_RUNS; r++) {
		memcpy(A, A_orig, bytes);
		total += gaussian_serial(A, x, n);
	}
	return total / NUM_RUNS;
}

double run_mpi(int v, double* A_orig, double* x, int n) {

	double total = 0.0;

	for (int r = 0; r < NUM_RUNS; r++) {
		total += versions[v](A_orig, x, n);
	}
	return total / NUM_RUNS;
}

int main(int argc, char** argv) {

	int rank, size, name_len;
	char processor_name[MPI_MAX_PROCESSOR_NAME];

	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	MPI_Get_processor_name(processor_name, &name_len);

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);
	int num_versions = sizeof(versions) / sizeof(versions[0]);

	FILE* csv = nullptr;

	if (rank == 0) {

		FILE* check = nullptr;
		bool new_file = (fopen_s(&check, "results_mpi.csv", "r") != 0);
		if (check) fclose(check);

		fopen_s(&csv, "results_mpi.csv", "a");
		if (csv && new_file) {
			fprintf(csv, "n,version,processes,time,speedup,efficiency,max_diff_vs_serial,residual\n");
		}

		printf("=====================================================================================\n");
		printf("  Gaussian Elimination with Partial Pivoting : Sequential vs MPI\n");
		printf("  Processes = %d, processor = %s, average of %d runs\n", size, processor_name, NUM_RUNS);
		printf("=====================================================================================\n");
	}

	for (int s = 0; s < num_sizes; s++) {

		int n = matrix_sizes[s];

		if (n % size != 0) {
			if (rank == 0) {
				printf("\n n = %d cannot be divided equally by %d processes, skipped.\n", n, size);
			}
			continue;
		}

		size_t elems = (size_t)n * (n + 1);
		double* A_orig = nullptr;
		double* A = nullptr;
		double* x_true = nullptr;
		double* x_serial = nullptr;
		double* x_par = new double[n];
		double ts = 0.0;

		if (rank == 0) {

			A_orig = new double[elems];
			A = new double[elems];
			x_true = new double[n];
			x_serial = new double[n];

			generate_system(A_orig, x_true, n);
			ts = run_serial(A_orig, A, x_serial, n);
			release_other_ranks(size);

			printf("\n-------------------------------------------------------------------------------------\n");
			printf(" n = %d\n", n);
			printf("-------------------------------------------------------------------------------------\n");
			printf(" %-20s %9s %12s %10s %11s %14s %12s\n",
				"Version", "Processes", "Time (s)", "Speedup", "Efficiency", "Diff vs serial", "Residual");
			printf(" %-20s %9d %12.6f %10s %11s %14s %12.3e\n",
				"Sequential", 1, ts, "1.000", "-", "-", residual(A_orig, x_serial, n));
			printf("   (error vs exact solution = %.3e)\n", max_difference(x_serial, x_true, n));

			if (csv) fprintf(csv, "%d,Sequential,1,%f,1,1,0,%e\n", n, ts, residual(A_orig, x_serial, n));
		}
		else {
			wait_for_rank0();
		}

		for (int v = 0; v < num_versions; v++) {

			double tp = run_mpi(v, A_orig, x_par, n);

			if (rank == 0) {

				double S = ts / tp;
				double E = S / size;
				double diff = max_difference(x_serial, x_par, n);
				double res = residual(A_orig, x_par, n);

				printf(" %-20s %9d %12.6f %10.3f %10.1f%% %14.3e %12.3e\n",
					version_names[v], size, tp, S, E * 100, diff, res);

				if (csv) fprintf(csv, "%d,%s,%d,%f,%f,%f,%e,%e\n",
					n, version_names[v], size, tp, S, E, diff, res);
			}
		}

		if (rank == 0) {
			delete[] A_orig;
			delete[] A;
			delete[] x_true;
			delete[] x_serial;
		}
		delete[] x_par;
	}

	if (rank == 0 && csv) {
		fclose(csv);
		printf("\nResults appended to results_mpi.csv\n");
	}

	MPI_Finalize();

	return 0;
}
