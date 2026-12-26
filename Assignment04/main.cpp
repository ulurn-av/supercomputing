#include <mpi.h>
#include <pthread.h>
#include <iostream>
#include <queue>
#include <vector>
#include <chrono>
#include <thread>
#include <cstdlib>

constexpr int TAG_REQUEST = 1;
constexpr int TAG_RESPONSE = 2;

struct Job {
    int jobSimulationTime;

    Job(int jst) : jobSimulationTime(jst) {}

    void process() {
        std::this_thread::sleep_for(
            std::chrono::milliseconds(jobSimulationTime)
        );
    }
};

struct ThreadArgs {
    int rank;
    int size;
};

std::queue<Job> jobQueue;
std::queue<Job> receivedQueue;

pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;

pthread_cond_t c_jobAdded = PTHREAD_COND_INITIALIZER;
pthread_cond_t c_needToFetch = PTHREAD_COND_INITIALIZER;

bool fetchFinished = false;
int lowWatermark = 2;

int completedJobs = 0;
int receivedJobs = 0;
int sentJobs = 0;
int requests = 0;
int rejectedRequests = 0;

size_t queueSize() {
    return jobQueue.size() + receivedQueue.size();
}

void* worker(void*) {
    while (true) {
        pthread_mutex_lock(&mutex);

        while (queueSize() == 0 && !fetchFinished) {
            pthread_cond_wait(&c_jobAdded, &mutex);
        }

        if (queueSize() == 0 && fetchFinished) {
            pthread_mutex_unlock(&mutex);
            break;
        }

        Job job(0);

        if (!receivedQueue.empty()) {
            job = receivedQueue.front();
            receivedQueue.pop();
        } else {
            job = jobQueue.front();
            jobQueue.pop();
        }

        if (lowWatermark >= 0 && queueSize() <= static_cast<size_t>(lowWatermark)) {
            pthread_cond_signal(&c_needToFetch);
        }

        pthread_mutex_unlock(&mutex);

        job.process();
        completedJobs++;
    }

    return nullptr;
}

void* fetcher(void* args) {
    ThreadArgs* data = static_cast<ThreadArgs*>(args);

    std::vector<bool> finished(data->size, false);

    finished[data->rank] = true;
    int finishedCount = (lowWatermark == -1) ? data->size : 1;

    int target = (data->rank + 1) % data->size;

    while (finishedCount < data->size) {
        pthread_mutex_lock(&mutex);

        while (queueSize() >
               static_cast<size_t>(lowWatermark)) {
            pthread_cond_wait(&c_needToFetch, &mutex);
        }

        pthread_mutex_unlock(&mutex);

        while (finished[target]) {
            target = (target + 1) % data->size;
        }

        int request = 1;
        int response = -1;

        MPI_Send(
            &request, 1, MPI_INT,
            target, TAG_REQUEST, MPI_COMM_WORLD
        );

        MPI_Recv(
            &response, 1, MPI_INT,
            target, TAG_RESPONSE, MPI_COMM_WORLD,
            MPI_STATUS_IGNORE
        );

        requests++;

        if (response != -1) {
            pthread_mutex_lock(&mutex);

            receivedQueue.push(Job(response));
            receivedJobs++;

            pthread_cond_signal(&c_jobAdded);

            pthread_mutex_unlock(&mutex);
        } else {
            finished[target] = true;
            finishedCount++;
            rejectedRequests++;
        }

        target = (target + 1) % data->size;
    }

    pthread_mutex_lock(&mutex);

    fetchFinished = true;
    pthread_cond_broadcast(&c_jobAdded);

    pthread_mutex_unlock(&mutex);

    return nullptr;
}

void* responder(void*) {
    while (true) {
        int request;
        MPI_Status status;

        MPI_Recv(
            &request, 1, MPI_INT,
            MPI_ANY_SOURCE, TAG_REQUEST,
            MPI_COMM_WORLD, &status
        );

        if (request == 0) {
            break;
        }

        int response = -1;

        pthread_mutex_lock(&mutex);

        if (!jobQueue.empty()) {
            Job job = jobQueue.front();
            jobQueue.pop();

            response = job.jobSimulationTime;
            sentJobs++;

            if (lowWatermark >= 0 && queueSize() <=
                static_cast<size_t>(lowWatermark)) {
                pthread_cond_signal(&c_needToFetch);
            }
        }

        pthread_mutex_unlock(&mutex);

        MPI_Send(
            &response, 1, MPI_INT,
            status.MPI_SOURCE, TAG_RESPONSE,
            MPI_COMM_WORLD
        );
    }

    return nullptr;
}

void checkThread(int result) {
    if (result != 0) {
        std::cerr << "pthread error: "
                  << result << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

int main(int argc, char** argv) {
    int provided;

    MPI_Init_thread(
        &argc, &argv,
        MPI_THREAD_MULTIPLE, &provided
    );

    if (provided < MPI_THREAD_MULTIPLE) {
        std::cerr << "MPI_THREAD_MULTIPLE is required"
                  << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    ThreadArgs args;

    MPI_Comm_rank(MPI_COMM_WORLD, &args.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &args.size);

    if (argc > 1) {
        lowWatermark = std::atoi(argv[1]);
    }

    if (lowWatermark < -1) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int initialJobs = 4 * (args.rank + 1);

    for (int i = 0; i < initialJobs; i++) {
        jobQueue.push(Job(200));
    }

    pthread_t workerThread;
    pthread_t fetcherThread;
    pthread_t responderThread;

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    checkThread(pthread_create(
        &responderThread, nullptr, responder, &args
    ));

    checkThread(pthread_create(
        &workerThread, nullptr, worker, &args
    ));

    checkThread(pthread_create(
        &fetcherThread, nullptr, fetcher, &args
    ));

    checkThread(pthread_join(workerThread, nullptr));
    checkThread(pthread_join(fetcherThread, nullptr));

    double elapsed = MPI_Wtime() - start;

    // Wait until all fetchers have finished.
    MPI_Barrier(MPI_COMM_WORLD);

    // Stop the local responder.
    int stop = 0;

    MPI_Send(
        &stop, 1, MPI_INT,
        args.rank, TAG_REQUEST, MPI_COMM_WORLD
    );

    checkThread(pthread_join(responderThread, nullptr));

    std::cout << "Rank " << args.rank
              << ": initial=" << initialJobs
              << ", completed=" << completedJobs
              << ", received=" << receivedJobs
              << ", sent=" << sentJobs
              << ", requests=" << requests
              << ", rejected=" << rejectedRequests
              << ", time=" << elapsed
              << " s" << std::endl;

    int localStats[] = {
        initialJobs,
        completedJobs,
        receivedJobs,
        sentJobs,
        requests,
        rejectedRequests
    };

    int totalStats[6] = {};
    double maxTime = 0;

    MPI_Reduce(
        localStats, totalStats,
        6, MPI_INT, MPI_SUM,
        0, MPI_COMM_WORLD
    );

    MPI_Reduce(
        &elapsed, &maxTime,
        1, MPI_DOUBLE, MPI_MAX,
        0, MPI_COMM_WORLD
    );

    if (args.rank == 0) {
        bool correct =
            totalStats[0] == totalStats[1] &&
            totalStats[2] == totalStats[3] &&
            totalStats[4] ==
                totalStats[2] + totalStats[5];

        std::cout << "Threshold: "
                  << lowWatermark << std::endl;
        std::cout << "Total initial jobs: "
                  << totalStats[0] << std::endl;
        std::cout << "Total completed jobs: "
                  << totalStats[1] << std::endl;
        std::cout << "Total transferred jobs: "
                  << totalStats[2] << std::endl;
        std::cout << "Total requests: "
                  << totalStats[4] << std::endl;
        std::cout << "Total rejected requests: "
                  << totalStats[5] << std::endl;
        std::cout << "Total execution time: "
                  << maxTime << " s" << std::endl;
        std::cout << "Correctness: "
                  << (correct ? "PASSED" : "FAILED")
                  << std::endl;
    }

    pthread_cond_destroy(&c_jobAdded);
    pthread_cond_destroy(&c_needToFetch);
    pthread_mutex_destroy(&mutex);

    MPI_Finalize();

    return 0;
}
