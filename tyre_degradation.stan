// Bayesian state-space model based on Cappello and Hoegh's Extension 1.
// Compound order throughout: HARD, MEDIUM, SOFT.
data {
  int<lower=1> n_laps;
  int<lower=1> n_observed;
  array[n_observed] int<lower=1, upper=n_laps> observed_lap;
  vector[n_observed] lap_time;
  array[n_laps] int<lower=1, upper=3> compound;
  array[n_laps] int<lower=0, upper=1> stint_start;
  vector<lower=0>[n_laps] prior_tyre_laps;
  vector<lower=0>[n_laps] race_fuel_kg;

  vector[3] anchor_median;
  vector<lower=0>[3] anchor_age;
  vector<lower=0>[3] anchor_sd;
  vector<lower=0>[3] known_anchor_fuel_kg;
  int<lower=0, upper=3> n_unknown_fuel;
  array[3] int<lower=0, upper=n_unknown_fuel> unknown_fuel_index;
  real<lower=0> practice_fuel_max_kg;

  int<lower=0, upper=1> use_freshness;
  int<lower=0, upper=1> use_paper_offsets;
}
parameters {
  vector<lower=0>[3] degradation;
  real<lower=0> fuel_effect;
  real<lower=0> sigma_lap;
  real<lower=0> sigma_state;
  vector<lower=0, upper=1>[n_unknown_fuel] practice_fuel_fraction;
  vector[3] anchor_error;
  vector[n_laps] state_error;
}
transformed parameters {
  vector[3] fresh_pace;
  vector[n_laps] expected_lap_time;
  {
    vector[3] anchor_fuel = known_anchor_fuel_kg;
    vector[3] center;
    vector[n_laps] pace;

    for (c in 1:3) {
      if (unknown_fuel_index[c] > 0) {
        anchor_fuel[c] = practice_fuel_max_kg * practice_fuel_fraction[unknown_fuel_index[c]];
      }
    }

    // Translate an observed median at its reference age and fuel load
    // to the model's fuel-free, tyre-age-zero scale.
    center = anchor_median - anchor_age .* degradation - fuel_effect * anchor_fuel;
    if (use_paper_offsets == 1) {
      // Apply the paper's offsets on the fresh-pace scale.
      center[1] = center[2] + 0.5;
      center[3] = center[2] - 0.5;
    }
    fresh_pace = center + anchor_sd .* anchor_error;

    pace[1] = fresh_pace[compound[1]]
              + use_freshness * prior_tyre_laps[1] * degradation[compound[1]]
              + 0.1 * state_error[1];
    for (t in 2:n_laps) {
      int c = compound[t];
      if (stint_start[t] == 1) {
        real reset = fresh_pace[c] + use_freshness * prior_tyre_laps[t] * degradation[c];
        pace[t] = reset + sigma_state * state_error[t];
      } else {
        pace[t] = pace[t - 1] + degradation[c] + sigma_state * state_error[t];
      }
    }
    expected_lap_time = pace + fuel_effect * race_fuel_kg;
  }
}
model {
  degradation ~ normal([0.01, 0.03, 0.05]', 0.10);
  // Broad regularization for the fuel effect (seconds per kilogram).
  fuel_effect ~ normal(0.030, 0.015);
  sigma_lap ~ normal(0.3, 0.1);
  sigma_state ~ normal(0.1, 0.1);
  anchor_error ~ std_normal();
  state_error ~ std_normal();
  practice_fuel_fraction ~ uniform(0, 1);
  lap_time ~ normal(expected_lap_time[observed_lap], sigma_lap);
}
generated quantities {
  vector[n_laps] predicted_lap_time;
  for (t in 1:n_laps) {
    predicted_lap_time[t] = normal_rng(expected_lap_time[t], sigma_lap);
  }
}
