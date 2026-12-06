# Parallel Gaussian Elimination with MPI

Solves a system of linear equations **Ax = b** with Gaussian elimination and partial pivoting, first sequentially and then in parallel with **MPI**, and compares the two on execution time, speedup and efficiency.

Written in C++ for the AMCS2103 Parallel and Distributed Computing assignment at TAR UMT (November 2026). In the group, each member built one parallel version of the same algorithm; this repository is my **MPI** version.

## How the parallel version works

1. Rank 0 generates a random n × n system with a known answer, so every result can be checked.
2. The rows are spread across processes with `MPI_Scatter`, in one of two layouts:
   - **Block (sectioned):** each process gets one continuous chunk of rows.
   - **Cyclic (interleaved):** rows are dealt out in turn, which keeps the work balanced as elimination moves down the matrix.
3. For each column:
   - `MPI_Allreduce` with `MPI_MAXLOC` finds the pivot row across all processes.
   - `MPI_Sendrecv_replace` swaps rows that live on different processes.
   - `MPI_Bcast` sends the pivot row to every process, which then eliminates its own rows.
4. Back substitution broadcasts each solved value of x, and `MPI_Reduce` collects the slowest process's time.

Every MPI answer is compared with the sequential answer and reported as PASS or FAIL.

## Results

On a 10-core laptop with n = 2048, the best result was about **3.5x speedup at 8 processes**, with answers identical to the sequential version. At 16 processes the run becomes slower and less stable, because there are more processes than physical cores and MS-MPI keeps polling the CPU while it waits for messages.

## Requirements

- Windows with Visual Studio 2022 (Desktop development with C++)
- [Microsoft MPI (MS-MPI)](https://learn.microsoft.com/message-passing-interface/microsoft-mpi): both the runtime and the SDK

The project reads the MS-MPI paths from the `MSMPI_INC` and `MSMPI_LIB64` environment variables that the MS-MPI installer sets, and links `msmpi.lib`.

## How to run

1. Open `mpi.sln` in Visual Studio and build in **Release | x64**.
2. Run it with a chosen number of processes:

   ```
   mpiexec -n 4 x64\Release\mpi.exe
   ```

3. Choose **[1] START GAUSSIAN WITH MPI** from the menu. The program runs a small 4 × 4 example, then tests matrix sizes 256, 512, 1024, 2048 and 4096 (each result is the average of 3 runs) and prints a summary.

To test scalability, run `run_mpi.bat`. It runs the program with 1, 2, 4, 8 and 16 processes and saves the times to `results_mpi.csv`.

## Files

| File | Purpose |
|---|---|
| `mpi.cpp` | Sequential baseline, MPI block and cyclic versions, timing and checks |
| `run_mpi.bat` | Runs the scalability test with 1–16 processes |
| `mpi.sln`, `mpi.vcxproj` | Visual Studio project with MS-MPI settings |
