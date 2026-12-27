#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using std::vector;

struct BeamSample {
    int id;
    double L, q, EI0;
    double x_crack_rel, depth, width_rel;
};

double get_EI(double x_rel, const BeamSample& s) {
    double d = (x_rel - s.x_crack_rel) / s.width_rel;
    return s.EI0 * (1.0 - s.depth * std::exp(-d * d));
}

vector<double> solve_linear(vector<vector<double>> A, vector<double> b) {
    int n = static_cast<int>(b.size());
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_val = std::abs(A[col][col]);
        for (int row = col + 1; row < n; ++row) {
            if (std::abs(A[row][col]) > max_val) {
                max_val = std::abs(A[row][col]);
                pivot = row;
            }
        }
        std::swap(A[col], A[pivot]);
        std::swap(b[col], b[pivot]);

        for (int row = col + 1; row < n; ++row) {
            double factor = A[row][col] / A[col][col];
            for (int k = col; k < n; ++k) {
                A[row][k] -= factor * A[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= A[i][j] * x[j];
        }
        x[i] = sum / A[i][i];
    }
    return x;
}

vector<double> run_fem(const BeamSample& s, int n_elem) {
    int n_nodes = n_elem + 1;
    int n_dof = 2 * n_nodes;
    double le = s.L / n_elem;

    vector<vector<double>> K(n_dof, vector<double>(n_dof, 0.0));
    vector<double> F(n_dof, 0.0);

    for (int e = 0; e < n_elem; ++e) {
        double x_rel_mid = (e + 0.5) / n_elem;
        double EI = get_EI(x_rel_mid, s);
        double c = EI / (le * le * le);
        double l2 = le * le;

        double ke[4][4] = {
            { 12 * c,  6 * le * c, -12 * c,  6 * le * c},
            {  6 * le * c, 4 * l2 * c, -6 * le * c, 2 * l2 * c},
            {-12 * c, -6 * le * c,  12 * c, -6 * le * c},
            {  6 * le * c, 2 * l2 * c, -6 * le * c, 4 * l2 * c}
        };

        double fe[4] = {
            s.q * le / 2.0,
            s.q * l2 / 12.0,
            s.q * le / 2.0,
            -s.q * l2 / 12.0
        };

        int map[4] = {2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3};
        for (int i = 0; i < 4; ++i) {
            F[map[i]] += fe[i];
            for (int j = 0; j < 4; ++j) {
                K[map[i]][map[j]] += ke[i][j];
            }
        }
    }

    int fixed_dofs[2] = {0, 2 * (n_nodes - 1)};
    for (int d : fixed_dofs) {
        for (int j = 0; j < n_dof; ++j) {
            K[d][j] = 0.0;
            K[j][d] = 0.0;
        }
        K[d][d] = 1.0;
        F[d] = 0.0;
    }

    return solve_linear(K, F);
}

int main() {
    const int n_samples = 1000;
    const int n_elem = 60;
    const int n_nodes = n_elem + 1;
    const vector<int> sensor_idx = {6, 14, 22, 30, 38, 46, 52, 56};

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist_L(1.0, 5.0);        // beam length (m)
    std::uniform_real_distribution<double> dist_q(0.5, 5.0);        // load (N/m)
    std::uniform_real_distribution<double> dist_EI0(1.0, 10.0);     // healthy EI
    std::uniform_real_distribution<double> dist_xc(0.15, 0.85);     // relative crack location
    std::uniform_real_distribution<double> dist_depth(0.10, 0.65);  // stiffness drop fraction
    std::uniform_real_distribution<double> dist_width(0.03, 0.08);  // relative crack width

    std::ofstream meta("data/dataset_samples.csv");
    std::ofstream sensors("data/dataset_sensors.csv");
    std::ofstream truth("data/dataset_truth.csv");

    meta << "id,L,q,EI0,x_crack_rel,depth,width_rel\n";
    sensors << "id,x_rel,w_noisy\n";
    truth << "id,x_rel,w,EI_true\n";

    meta << std::fixed << std::setprecision(6);
    sensors << std::fixed << std::setprecision(8);
    truth << std::fixed << std::setprecision(8);

    for (int id = 0; id < n_samples; ++id) {
        BeamSample s{
            id,
            dist_L(rng),
            dist_q(rng),
            dist_EI0(rng),
            dist_xc(rng),
            dist_depth(rng),
            dist_width(rng)
        };

        vector<double> u = run_fem(s, n_elem);

        double max_w = 0.0;
        for (int i = 0; i < n_nodes; ++i) {
            if (u[2 * i] > max_w) max_w = u[2 * i];
        }

        std::normal_distribution<double> noise(0.0, 0.01 * max_w);

        meta << id << "," << s.L << "," << s.q << "," << s.EI0 << ","
             << s.x_crack_rel << "," << s.depth << "," << s.width_rel << "\n";

        for (int i = 0; i < n_nodes; ++i) {
            double x_rel = static_cast<double>(i) / n_elem;
            truth << id << "," << x_rel << "," << u[2 * i] << "," << get_EI(x_rel, s) << "\n";
        }

        for (int idx : sensor_idx) {
            double x_rel = static_cast<double>(idx) / n_elem;
            double w_noisy = u[2 * idx] + noise(rng);
            sensors << id << "," << x_rel << "," << w_noisy << "\n";
        }
    }

    meta.close();
    sensors.close();
    truth.close();

    std::cout << "Generated " << n_samples << " parametric beam samples in data/\n";
    return 0;
}