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

void forward_elimination(double* A, int n) {

	int m = n + 1;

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
}

void back_substitution(double* A, double* x, int n) {

	int m = n + 1;

	for (int k = n - 1; k >= 0; k--) {
		x[k] = A[k * m + n] / A[k * m + k];
		for (int i = 0; i < k; i++) {
			A[i * m + n] -= A[i * m + k] * x[k];
		}
	}
}

double gaussian_serial(double* A, double* x, int n) {

	double time = MPI_Wtime();

	forward_elimination(A, n);
	back_substitution(A, x, n);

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

constexpr int LINE_WIDTH = 112;
constexpr int DEMO_N = 4;
constexpr double TOLERANCE = 1e-6;

typedef double (*mpi_func)(double*, double*, int);

const char* version_names[] = { "MPI sectioned", "MPI interleaved" };
mpi_func versions[] = { gaussian_mpi_sectioned, gaussian_mpi_interleaved };
int num_versions = sizeof(versions) / sizeof(versions[0]);

int world_rank = 0;
int world_size = 1;
char processor_name[MPI_MAX_PROCESSOR_NAME];
FILE* csv = nullptr;

struct Summary {
	int total_checks;
	int passed_checks;
	double best_size_speedup;
	const char* best_size_version;
	int best_size_n;
};

void print_line(char c) {

	for (int i = 0; i < LINE_WIDTH; i++) putchar(c);
	putchar('\n');
}

void print_center(const char* text) {

	int pad = (LINE_WIDTH - (int)strlen(text)) / 2;
	if (pad < 0) pad = 0;
	printf("%*s%s\n", pad, "", text);
}

void print_title(const char* text) {

	printf("\n");
	print_line('=');
	print_center(text);
	print_line('=');
}

void print_subtitle(const char* text) {

	printf("\n %s\n", text);
	print_line('-');
}

void print_progress(const char* text) {

	printf(" Running %-40s\r", text);
	fflush(stdout);
}

const char* pass_fail(double error) {
	return error < TOLERANCE ? "PASS" : "FAIL";
}

void record_check(Summary& sum, double error) {

	sum.total_checks++;
	if (error < TOLERANCE) sum.passed_checks++;
}

void print_equations(double* A, int n) {

	int m = n + 1;

	for (int i = 0; i < n; i++) {
		printf("   ");
		for (int j = 0; j < n; j++) {
			double v = A[i * m + j];
			if (j == 0) printf("%8.3f x%d", v, j + 1);
			else printf("  %c %7.3f x%d", v < 0 ? '-' : '+', fabs(v), j + 1);
		}
		printf("  = %9.3f\n", A[i * m + n]);
	}
}

void print_matrix(double* A, int n) {

	int m = n + 1;

	for (int i = 0; i < n; i++) {
		printf("   [");
		for (int j = 0; j < n; j++) {
			double v = A[i * m + j];
			printf(" %9.3f", fabs(v) < 1e-12 ? 0.0 : v);
		}
		printf("   | %10.3f ]\n", A[i * m + n]);
	}
}

void print_solution(const char* name, double* x, double* x_true, int n, bool show_check) {

	printf("   %-24s x = [", name);
	for (int i = 0; i < n; i++) printf(" %10.6f", x[i]);
	printf(" ]");
	if (show_check) printf("   %s", pass_fail(max_difference(x, x_true, n)));
	printf("\n");
}

void release_other_ranks() {

	int signal = 1;
	for (int r = 1; r < world_size; r++) {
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

void run_demo(Summary& sum) {

	int n = DEMO_N;
	size_t elems = (size_t)n * (n + 1);

	double* A_orig = nullptr;
	double* A = nullptr;
	double* x_true = nullptr;
	double* x_serial = nullptr;
	double* x_par = new double[n];

	if (world_rank == 0) {

		A_orig = new double[elems];
		A = new double[elems];
		x_true = new double[n];
		x_serial = new double[n];

		generate_system(A_orig, x_true, n);

		print_title("PART 1 : SMALL EXAMPLE (4 x 4 SYSTEM OF LINEAR EQUATIONS)");

		printf("\n Solve the following system of linear equations:\n\n");
		print_equations(A_orig, n);

		print_subtitle("Augmented matrix [ A | b ]");
		print_matrix(A_orig, n);

		memcpy(A, A_orig, elems * sizeof(double));
		forward_elimination(A, n);

		print_subtitle("After forward elimination with partial pivoting (upper triangular matrix)");
		print_matrix(A, n);

		back_substitution(A, x_serial, n);

		print_subtitle("Solution after back substitution");
		print_solution("Exact solution", x_true, x_true, n, false);
		print_solution("Sequential", x_serial, x_true, n, true);
		record_check(sum, max_difference(x_serial, x_true, n));
	}

	if (n % world_size == 0) {
		for (int v = 0; v < num_versions; v++) {
			versions[v](A_orig, x_par, n);
			if (world_rank == 0) {
				char name[64];
				sprintf_s(name, "%s (%d proc)", version_names[v], world_size);
				print_solution(name, x_par, x_true, n, true);
				record_check(sum, max_difference(x_par, x_true, n));
			}
		}
	}
	else if (world_rank == 0) {
		printf("   (MPI versions are skipped here because %d rows cannot be shared equally by %d processes.)\n",
			n, world_size);
	}

	if (world_rank == 0) {
		delete[] A_orig;
		delete[] A;
		delete[] x_true;
		delete[] x_serial;
	}
	delete[] x_par;
}

void run_size_test(Summary& sum) {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);

	if (world_rank == 0) {
		char title[128];
		sprintf_s(title, "PART 2 : PERFORMANCE TEST - DIFFERENT MATRIX SIZES (%d PROCESSES)", world_size);
		print_title(title);
	}

	for (int s = 0; s < num_sizes; s++) {

		int n = matrix_sizes[s];

		if (n % world_size != 0) {
			if (world_rank == 0) {
				printf("\n Matrix size %d x %d skipped: %d rows cannot be shared equally by %d processes.\n",
					n, n, n, world_size);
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

		if (world_rank == 0) {

			A_orig = new double[elems];
			A = new double[elems];
			x_true = new double[n];
			x_serial = new double[n];

			generate_system(A_orig, x_true, n);

			char subtitle[64];
			sprintf_s(subtitle, "Matrix size : %d x %d", n, n);
			print_subtitle(subtitle);
			printf(" %-24s %10s %12s %10s %11s %12s %12s %7s\n",
				"Version", "Processes", "Time (s)", "Speedup", "Efficiency", "Max error", "Residual", "Check");
			print_line('-');

			print_progress("Sequential ...");
			ts = run_serial(A_orig, A, x_serial, n);
			release_other_ranks();

			double err = max_difference(x_serial, x_true, n);
			double res = residual(A_orig, x_serial, n);

			printf(" %-24s %10d %12.6f %10s %11s %12.3e %12.3e %7s\n",
				"Sequential", 1, ts, "1.000", "-", err, res, pass_fail(err));
			record_check(sum, err);

			if (csv) fprintf(csv, "%d,Sequential,1,%f,1,1,%e,%e\n", n, ts, err, res);
		}
		else {
			wait_for_rank0();
		}

		for (int v = 0; v < num_versions; v++) {

			if (world_rank == 0) {
				char progress[64];
				sprintf_s(progress, "%s ...", version_names[v]);
				print_progress(progress);
			}

			double tp = run_mpi(v, A_orig, x_par, n);

			if (world_rank == 0) {

				double S = ts / tp;
				double E = S / world_size;
				double diff = max_difference(x_serial, x_par, n);
				double res = residual(A_orig, x_par, n);

				printf(" %-24s %10d %12.6f %10.3f %10.1f%% %12.3e %12.3e %7s\n",
					version_names[v], world_size, tp, S, E * 100, diff, res, pass_fail(diff));
				record_check(sum, diff);

				if (S > sum.best_size_speedup) {
					sum.best_size_speedup = S;
					sum.best_size_version = version_names[v];
					sum.best_size_n = n;
				}

				if (csv) fprintf(csv, "%d,%s,%d,%f,%f,%f,%e,%e\n",
					n, version_names[v], world_size, tp, S, E, diff, res);
			}
		}

		if (world_rank == 0) {
			delete[] A_orig;
			delete[] A;
			delete[] x_true;
			delete[] x_serial;
		}
		delete[] x_par;
	}

	if (world_rank == 0) {
		printf("\n Max error : Sequential is compared with the exact solution, MPI versions are compared with Sequential.\n");
	}
}

void print_summary(Summary& sum, double total_time) {

	print_title("SUMMARY");

	printf("\n   %-32s : %.3fx  (%s, n = %d, %d processes)\n",
		"Highest speedup (Part 2)", sum.best_size_speedup, sum.best_size_version, sum.best_size_n, world_size);
	printf("   %-32s : %d\n", "Processes used", world_size);
	printf("   %-32s : %s  (%d / %d results correct)\n",
		"Verification", sum.passed_checks == sum.total_checks ? "ALL PASS" : "SOME FAILED",
		sum.passed_checks, sum.total_checks);
	printf("   %-32s : results_mpi.csv (appended)\n", "Results saved to");
	printf("   %-32s : %.1f s\n", "Total running time", total_time);
	printf("   %-32s : run run_mpi.bat to test 1, 2, 4, 8 and 16 processes\n", "Scalability test");

	print_title("COMPUTATION COMPLETED");
}

void run_gaussian_mpi() {

	Summary sum = { 0, 0, 0.0, "-", 0 };
	double start = MPI_Wtime();

	if (world_rank == 0) {

		FILE* check = nullptr;
		bool new_file = (fopen_s(&check, "results_mpi.csv", "r") != 0);
		if (check) fclose(check);

		fopen_s(&csv, "results_mpi.csv", "a");
		if (csv && new_file) {
			fprintf(csv, "n,version,processes,time,speedup,efficiency,max_error,residual\n");
		}
	}

	run_demo(sum);
	run_size_test(sum);

	if (world_rank == 0) {
		if (csv) {
			fclose(csv);
			csv = nullptr;
		}
		print_summary(sum, MPI_Wtime() - start);
	}
}

void print_banner() {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);

	printf("\n");
	print_line('=');
	print_center("GAUSSIAN ELIMINATION SYSTEM");
	print_center("Sequential vs MPI  |  Gaussian Elimination with Partial Pivoting");
	print_line('=');

	printf(" System information\n");
	printf("   %-22s : %d\n", "MPI processes", world_size);
	printf("   %-22s : %s\n", "Processor name", processor_name);
	printf("   %-22s :", "Matrix sizes");
	for (int s = 0; s < num_sizes; s++) printf(" %d", matrix_sizes[s]);
	printf("\n");
	printf("   %-22s : %d (average time is reported)\n", "Runs per result", NUM_RUNS);
	print_line('=');
}

int show_menu() {

	int choice = 0;

	printf("\n");
	print_line('-');
	print_center("MAIN MENU");
	print_line('-');
	printf("   [1] START GAUSSIAN WITH MPI\n");
	printf("   [2] END\n");
	print_line('-');
	printf(" Enter your choice: ");
	fflush(stdout);

	int result = scanf_s("%d", &choice);

	if (result == EOF) {
		return 2;
	}
	if (result != 1) {
		int c;
		while ((c = getchar()) != '\n' && c != EOF);
		return 0;
	}
	return choice;
}

int main(int argc, char** argv) {

	int name_len;
	int choice = 0;

	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &world_size);
	MPI_Get_processor_name(processor_name, &name_len);

	if (world_rank == 0) {
		print_banner();
	}

	do {
		if (world_rank == 0) {
			choice = show_menu();
		}

		MPI_Bcast(&choice, 1, MPI_INT, 0, MPI_COMM_WORLD);

		if (choice == 1) {
			run_gaussian_mpi();
		}
		else if (world_rank == 0) {
			if (choice == 2) print_title("PROGRAM ENDED");
			else printf(" Invalid choice, please enter 1 or 2.\n");
		}

		MPI_Barrier(MPI_COMM_WORLD);

	} while (choice != 2);

	MPI_Finalize();

	return 0;
}
