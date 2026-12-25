#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

constexpr double a = 1.0e5;

struct Block {
    int start;
    int count;
};

// Split the n interior points, distributing the remainder evenly.
Block split(int n, int p, int coord) {
    return {1 + coord * (n / p) + std::min(coord, n % p),
            n / p + (coord < n % p ? 1 : 0)};
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 64;
    double eps = 1.0e-8;
    int dims[2] = {0, 0};

    try {
        if (argc != 1 && argc != 2 && argc != 3 && argc != 5)
            throw std::invalid_argument("argument count");
        if (argc >= 2) n = std::stoi(argv[1]);
        if (argc >= 3) eps = std::stod(argv[2]);
        if (argc == 5) {
            dims[0] = std::stoi(argv[3]);
            dims[1] = std::stoi(argv[4]);
            if (dims[0] < 1 || dims[1] < 1 ||
                static_cast<long long>(dims[0]) * dims[1] != size)
                throw std::invalid_argument("process grid");
        }
        if (n < 3 || !std::isfinite(eps) || eps <= 0 ||
            provided < MPI_THREAD_FUNNELED)
            throw std::invalid_argument("invalid parameters or MPI thread support");
    } catch (const std::exception&) {
        if (rank == 0) std::cerr << "Usage: poisson [N [epsilon [Px Py]]]; "
                                  << "Px*Py must equal the number of ranks\n";
        MPI_Finalize();
        return 1;
    }

    MPI_Dims_create(size, 2, dims);
    if (dims[0] > n - 2 || dims[1] > n - 2) {
        if (rank == 0) std::cerr << "Grid is too small for this process topology\n";
        MPI_Finalize();
        return 1;
    }

    int periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    int coords[2], left, right, down, up;
    MPI_Cart_coords(cart, rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);

    // Check actual node placement, not just the requested allocation.
    MPI_Comm shared;
    MPI_Comm_split_type(cart, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shared);
    int local_rank, local_size;
    MPI_Comm_rank(shared, &local_rank);
    MPI_Comm_size(shared, &local_size);
    int leader = (local_rank == 0);
    int nodes = 0, min_ranks = 0, max_ranks = 0;
    MPI_Reduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, 0, cart);
    MPI_Reduce(&local_size, &min_ranks, 1, MPI_INT, MPI_MIN, 0, cart);
    MPI_Reduce(&local_size, &max_ranks, 1, MPI_INT, MPI_MAX, 0, cart);
    MPI_Comm_free(&shared);

    const Block bx = split(n - 2, dims[0], coords[0]);
    const Block by = split(n - 2, dims[1], coords[1]);
    const int lx = bx.count, ly = by.count;
    const int nz = n;  // z is not decomposed
    const std::size_t sx = static_cast<std::size_t>(ly + 2) * nz;
    const std::size_t sy = static_cast<std::size_t>(nz);
    const std::size_t total = static_cast<std::size_t>(lx + 2) * sx;
    auto index = [=](int i, int j, int k) {
        return static_cast<std::size_t>(i) * sx + static_cast<std::size_t>(j) * sy + k;
    };

    // The local array includes one ghost layer on each x/y face.
    std::vector<double> current(total), next(total);
    double* old = current.data();
    double* fresh = next.data();

    const double h = 2.0 / (n - 1);
    const double h2 = h * h;
    const double inv = 1.0 / (6.0 + a * h2);

    std::vector<double> xs(lx + 2), ys(ly + 2), zs(nz);
    for (int i = 0; i <= lx + 1; ++i) {
        double x = -1.0 + (bx.start + i - 1) * h;
        xs[i] = x * x;
    }
    for (int j = 0; j <= ly + 1; ++j) {
        double y = -1.0 + (by.start + j - 1) * h;
        ys[j] = y * y;
    }
    for (int k = 0; k < nz; ++k) {
        double z = -1.0 + k * h;
        zs[k] = z * z;
    }

    omp_set_dynamic(0);
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    int min_threads = 0, max_threads = 0;
    MPI_Reduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, 0, cart);
    MPI_Reduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, 0, cart);

    #pragma omp parallel for collapse(2) schedule(static) if(threads > 1)
    for (int i = 0; i <= lx + 1; ++i)
        for (int j = 0; j <= ly + 1; ++j)
            for (int k = 0; k < nz; ++k) {
                int gx = bx.start + i - 1, gy = by.start + j - 1;
                bool boundary = gx == 0 || gx == n - 1 ||
                                gy == 0 || gy == n - 1 ||
                                k == 0 || k == n - 1;
                old[index(i,j,k)] = fresh[index(i,j,k)] =
                    boundary ? xs[i] + ys[j] + zs[k] : 0.0;
            }

    // One x face is contiguous; one y face consists of strided z rows.
    MPI_Datatype xface, yface;
    MPI_Type_contiguous(ly * nz, MPI_DOUBLE, &xface);
    MPI_Type_vector(lx, nz, static_cast<int>(sx), MPI_DOUBLE, &yface);
    MPI_Type_commit(&xface);
    MPI_Type_commit(&yface);

    // Formula from the discretized equation, with analytically known rho.
    auto calculate_row = [&](int i, int j) {
        double row_max = 0.0;
        const double xy = xs[i] + ys[j];
        const std::size_t base = index(i,j,0);
        for (int k = 1; k < nz - 1; ++k) {
            const std::size_t q = base + k;
            const double rho = 6.0 - a * (xy + zs[k]);
            const double sum = old[q - sx] + old[q + sx]
                             + old[q - sy] + old[q + sy]
                             + old[q - 1] + old[q + 1];
            fresh[q] = (sum - h2 * rho) * inv;
            row_max = std::max(row_max, std::abs(fresh[q] - old[q]));
        }
        return row_max;
    };

    const int iteration_limit = 1000000;
    int iterations = 0;
    double change = std::numeric_limits<double>::infinity();
    MPI_Barrier(cart);
    const double start_time = MPI_Wtime();

    while (iterations < iteration_limit && change >= eps) {
        double local_change = 0.0;

        // Compute outgoing faces before starting nonblocking messages.
        #pragma omp parallel for collapse(2) schedule(static) reduction(max:local_change) if(threads > 1)
        for (int i = 1; i <= lx; ++i)
            for (int j = 1; j <= ly; ++j)
                if (i == 1 || i == lx || j == 1 || j == ly)
                    local_change = std::max(local_change, calculate_row(i,j));

        MPI_Request req[8];
        MPI_Irecv(fresh + index(0,1,0), 1, xface, left,  1, cart, &req[0]);
        MPI_Irecv(fresh + index(lx+1,1,0), 1, xface, right, 0, cart, &req[1]);
        MPI_Irecv(fresh + index(1,0,0), 1, yface, down,  3, cart, &req[2]);
        MPI_Irecv(fresh + index(1,ly+1,0), 1, yface, up, 2, cart, &req[3]);
        MPI_Isend(fresh + index(1,1,0), 1, xface, left,  0, cart, &req[4]);
        MPI_Isend(fresh + index(lx,1,0), 1, xface, right, 1, cart, &req[5]);
        MPI_Isend(fresh + index(1,1,0), 1, yface, down,  2, cart, &req[6]);
        MPI_Isend(fresh + index(1,ly,0), 1, yface, up, 3, cart, &req[7]);

        // No incoming halo is needed here. Send buffers are not modified.
        #pragma omp parallel for collapse(2) schedule(static) reduction(max:local_change) if(threads > 1)
        for (int i = 2; i < lx; ++i)
            for (int j = 2; j < ly; ++j)
                local_change = std::max(local_change, calculate_row(i,j));

        // Collect the global norm while the halo exchanges may still be active.
        MPI_Request norm_request;
        MPI_Iallreduce(&local_change, &change, 1, MPI_DOUBLE, MPI_MAX, cart, &norm_request);
        MPI_Waitall(8, req, MPI_STATUSES_IGNORE);
        MPI_Wait(&norm_request, MPI_STATUS_IGNORE);
        std::swap(old, fresh);
        ++iterations;
    }

    const double local_time = MPI_Wtime() - start_time;
    double time = 0.0;
    MPI_Reduce(&local_time, &time, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    // Error against the exact analytical solution, excluding ghost copies.
    double local_error = 0.0;
    #pragma omp parallel for collapse(2) schedule(static) reduction(max:local_error) if(threads > 1)
    for (int i = 1; i <= lx; ++i)
        for (int j = 1; j <= ly; ++j)
            for (int k = 0; k < nz; ++k)
                local_error = std::max(local_error,
                    std::abs(old[index(i,j,k)] - (xs[i] + ys[j] + zs[k])));
    double error = 0.0;
    MPI_Reduce(&local_error, &error, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    if (rank == 0) {
        std::cout << "N,ranks,threads_min,threads_max,px,py,nodes,ranks_per_node_min,ranks_per_node_max,iterations,time_s,max_change,max_error,converged\n"
                  << n << ',' << size << ',' << min_threads << ',' << max_threads
                  << ',' << dims[0] << ',' << dims[1] << ',' << nodes
                  << ',' << min_ranks << ',' << max_ranks << ',' << iterations
                  << ',' << std::setprecision(12) << time << ',' << change << ','
                  << error << ',' << (change < eps ? 1 : 0) << '\n';
    }

    MPI_Type_free(&xface);
    MPI_Type_free(&yface);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return change < eps ? 0 : 2;
}
