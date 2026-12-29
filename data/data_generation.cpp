#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <iomanip>
#include <filesystem>

namespace fs = std::filesystem;

// linear solver using Gaussian elimination with partial pivoting
std::vector<double> solve_linear_system(std::vector<std::vector<double>> A, std::vector<double> b) {
    int n = static_cast<int>(b.size());
    for (int col = 0; col < n; ++col) {
        // find largest pivot in column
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

        double diag = A[col][col];
        for (int row = col + 1; row < n; ++row) {
            double factor = A[row][col] / diag;
            for (int k = col; k < n; ++k) {
                A[row][k] -= factor * A[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    std::vector<double> x(n, 0.0);
    for (int row = n - 1; row >= 0; --row) {
        double sum = b[row];
        for (int k = row + 1; k < n; ++k) {
            sum -= A[row][k] * x[k];
        }
        x[row] = sum / A[row][row];
    }
    return x;
}

double eval_ei(double x_rel, double EI0, int is_cracked, double xc, double depth, double sigma) {
    if (is_cracked == 0) return EI0;
    double z = (x_rel - xc) / sigma;
    double crack = depth * std::exp(-0.5 * z * z);
    return EI0 * (1.0 - crack);
}

// 1D simply supported Euler-Bernoulli beam FEM using Hermite cubic elements
void solve_beam_fem(
    double L, double q, double EI0,
    int is_cracked, double xc, double depth, double sigma,
    int n_elem,
    std::vector<double>& x_rel_out,
    std::vector<double>& w_out,
    std::vector<double>& ei_out
) {
    int n_nodes = n_elem + 1;
    int n_dof = 2 * n_nodes;
    double h = L / n_elem;

    std::vector<std::vector<double>> K(n_dof, std::vector<double>(n_dof, 0.0));
    std::vector<double> F(n_dof, 0.0);

    for (int e = 0; e < n_elem; ++e) {
        double x_mid_rel = (e + 0.5) / n_elem;
        double ei = eval_ei(x_mid_rel, EI0, is_cracked, xc, depth, sigma);
        double coef = ei / (h * h * h);

        double ke[4][4] = {
            { 12.0 * coef,       6.0 * h * coef,      -12.0 * coef,       6.0 * h * coef },
            {  6.0 * h * coef,   4.0 * h * h * coef,   -6.0 * h * coef,   2.0 * h * h * coef },
            {-12.0 * coef,      -6.0 * h * coef,       12.0 * coef,      -6.0 * h * coef },
            {  6.0 * h * coef,   2.0 * h * h * coef,   -6.0 * h * coef,   4.0 * h * h * coef }
        };

        double fe[4] = {
            q * h / 2.0,
            q * h * h / 12.0,
            q * h / 2.0,
            -q * h * h / 12.0
        };

        int idx[4] = { 2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3 };
        for (int i = 0; i < 4; ++i) {
            F[idx[i]] += fe[i];
            for (int j = 0; j < 4; ++j) {
                K[idx[i]][idx[j]] += ke[i][j];
            }
        }
    }

    // fix w(0) = 0 and w(L) = 0 for simple supports
    int fixed0 = 0;
    int fixed1 = 2 * n_elem;
    std::vector<int> free_dofs;
    for (int d = 0; d < n_dof; ++d) {
        if (d != fixed0 && d != fixed1) free_dofs.push_back(d);
    }

    int n_free = static_cast<int>(free_dofs.size());
    std::vector<std::vector<double>> K_red(n_free, std::vector<double>(n_free, 0.0));
    std::vector<double> F_red(n_free, 0.0);

    for (int i = 0; i < n_free; ++i) {
        F_red[i] = F[free_dofs[i]];
        for (int j = 0; j < n_free; ++j) {
            K_red[i][j] = K[free_dofs[i]][free_dofs[j]];
        }
    }

    std::vector<double> u_red = solve_linear_system(K_red, F_red);
    std::vector<double> u(n_dof, 0.0);
    for (int i = 0; i < n_free; ++i) {
        u[free_dofs[i]] = u_red[i];
    }

    x_rel_out.resize(n_nodes);
    w_out.resize(n_nodes);
    ei_out.resize(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        double xr = static_cast<double>(i) / n_elem;
        x_rel_out[i] = xr;
        w_out[i] = u[2 * i];
        ei_out[i] = eval_ei(xr, EI0, is_cracked, xc, depth, sigma);
    }
}

// linear interpolation of deflection w at x_rel
double interp1d(const std::vector<double>& x, const std::vector<double>& y, double xq) {
    if (xq <= x.front()) return y.front();
    if (xq >= x.back()) return y.back();
    auto it = std::lower_bound(x.begin(), x.end(), xq);
    int idx = static_cast<int>(it - x.begin());
    double t = (xq - x[idx - 1]) / (x[idx] - x[idx - 1]);
    return y[idx - 1] + t * (y[idx] - y[idx - 1]);
}

int main() {
    const int n_samples = 1200;
    const double healthy_ratio = 0.30;   // 30% healthy, 70% cracked beams
    const int n_elem = 60;
    const int n_sensors = 8;
    const double noise_std_pct = 0.005;  // Gaussian noise std as fraction of max deflection
    const std::string out_dir = "data";

    fs::create_directories(out_dir);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist_L(2.0, 6.0);
    std::uniform_real_distribution<double> dist_q(0.5, 3.0);
    std::uniform_real_distribution<double> dist_EI0(5.0, 15.0);
    std::uniform_real_distribution<double> dist_xc(0.15, 0.85);
    std::uniform_real_distribution<double> dist_depth(0.10, 0.70);
    std::uniform_real_distribution<double> dist_sigma(0.02, 0.06);
    std::normal_distribution<double> dist_noise(0.0, 1.0);

    // create and shuffle healthy/cracked labels
    int n_healthy = static_cast<int>(n_samples * healthy_ratio);
    int n_cracked = n_samples - n_healthy;
    std::vector<int> labels(n_samples, 1);
    for (int i = 0; i < n_healthy; ++i) labels[i] = 0;
    std::shuffle(labels.begin(), labels.end(), rng);

    // 8 sensor positions along [0.10, 0.90]
    std::vector<double> sensor_x(n_sensors);
    for (int i = 0; i < n_sensors; ++i) {
        sensor_x[i] = 0.10 + (0.80 * i) / (n_sensors - 1);
    }

    std::ofstream f_samples(out_dir + "/dataset_samples.csv");
    std::ofstream f_truth(out_dir + "/dataset_truth.csv");
    std::ofstream f_sensors(out_dir + "/dataset_sensors.csv");

    f_samples << "id,L,q,EI0,is_cracked,x_crack_rel,depth,sigma\n";
    f_truth   << "id,x_rel,w,EI_true\n";
    f_sensors << "id,x_rel,w_noisy\n";

    std::cout << "Generating " << n_samples << " shuffled beams ("
              << n_healthy << " healthy, " << n_cracked << " cracked)...\n";

    for (int sid = 0; sid < n_samples; ++sid) {
        int is_cracked = labels[sid];
        double L = dist_L(rng);
        double q = dist_q(rng);
        double EI0 = dist_EI0(rng);

        double xc = 0.0, depth = 0.0, sigma = 0.0;
        if (is_cracked == 1) {
            xc = dist_xc(rng);
            depth = dist_depth(rng);
            sigma = dist_sigma(rng);
        }

        std::vector<double> x_rel, w_true, ei_true;
        solve_beam_fem(L, q, EI0, is_cracked, xc, depth, sigma, n_elem, x_rel, w_true, ei_true);

        f_samples << sid << "," << std::fixed << std::setprecision(5)
                  << L << "," << q << "," << EI0 << ","
                  << is_cracked << "," << xc << "," << depth << "," << sigma << "\n";

        double w_max = 0.0;
        for (size_t i = 0; i < x_rel.size(); ++i) {
            f_truth << sid << "," << std::fixed << std::setprecision(5) << x_rel[i]
                    << "," << std::scientific << std::setprecision(8)
                    << w_true[i] << "," << ei_true[i] << "\n";
            w_max = std::max(w_max, std::abs(w_true[i]));
        }

        double noise_scale = noise_std_pct * w_max;
        for (double sx : sensor_x) {
            double w_clean = interp1d(x_rel, w_true, sx);
            double w_noisy = w_clean + noise_scale * dist_noise(rng);
            f_sensors << sid << "," << std::fixed << std::setprecision(5) << sx
                      << "," << std::scientific << std::setprecision(8) << w_noisy << "\n";
        }
    }

    std::cout << "Saved CSV files to " << out_dir << "/\n";
    return 0;
}