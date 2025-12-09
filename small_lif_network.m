% Small LIF Network Simulation (5 Neurons)
% ---------------------------------------------------------
% Parameters:
% - 5 Neurons (LIF)
% - Excitatory & Inhibitory connections
% - Input: Sinusoidal (10Hz, 30nA) + Gaussian Noise (sig=5nA)

clear; clc; close all;

%% 1. Network & Neuron Parameters
num_neurons = 5;
T_total = 1.0;      % Increased time to 1.0s for better correlation stats
dt = 0.0001;        % Time step (0.1 ms)
time = 0:dt:T_total;
num_steps = length(time);
gaussian_noise = 5;  % noise measured in nA
Amplitude = 30;      % amplitude measured in nA

% LIF Constants
tau_m = 0.020;      % Membrane time constant (20 ms)
V_rest = -70;       % Resting potential (mV)
V_reset = -75;      % Reset potential (mV)
V_thresh = -55;     % Spiking threshold (mV)
R_m = 1;            % Membrane resistance (1 MOhm)

excitation_mode = 'mixed';     % different excitatory mode
                                        % full_excitatory
                                        % full_inhibitory
                                        % mixed



%% 2. Define Weight Matrix (Structure)
% Rows = Destination, Cols = Source
% Positive = Excitatory, Negative = Inhibitory
rng(42); % Seed for reproducibility

W = (rand(num_neurons)  - 0.75) * 20;  % The default weight matrix is mixed

switch excitation_mode
        case 'full_excitatory'
        W = rand(num_neurons) * 20; % Create random weights for excitatory connections
        case 'full_inhibitory'
        W = -(rand(num_neurons) * 20); % Create random weights for inhibitory connections
        case 'mixed'
        W = (rand(num_neurons) - 0.75) * 20;  % Create mixed weights for excitatory and inhibitory connections
end

W(1:num_neurons+1:end) = 0; % Remove self-connections

%% 3. Initialization
V = zeros(num_neurons, num_steps); 
V(:,1) = V_rest;                   
spike_raster = zeros(num_neurons, num_steps); 

%% 4. Simulation Loop
for t = 2:num_steps
    
    % Input: 10Hz Sine + Noise
    current_time = time(t);
    I_sin = Amplitude * sin(2 * pi * 10 * current_time);
    I_noise = gaussian_noise * randn(num_neurons, 1);
    I_ext = I_sin + I_noise;
    
    % Synaptic Input
    spikes_prev = spike_raster(:, t-1);
    I_syn = W * spikes_prev * 50; % *50 is synaptic efficacy scaling
    
    % LIF Update
    I_total = I_ext + I_syn;
    dV = (-(V(:, t-1) - V_rest) + R_m * I_total) / tau_m;
    V(:, t) = V(:, t-1) + dV * dt;
    
    % Spiking Logic
    did_spike = V(:, t) >= V_thresh;
    if any(did_spike)
        spike_raster(did_spike, t) = 1;
        V(did_spike, t) = V_reset;
        V(did_spike, t-1) = 0; % Cosmetic spike drawing
    end
end

%% 5. Analysis: Calculate Functional Correlation
% To correlate spike trains, we smooth them first to get a "firing rate"
% Gaussian kernel width = 50ms
window_width = round(0.050 / dt); 

% Manually create Gaussian kernel (avoids Signal Processing Toolbox)
x_vals = linspace(-3, 3, window_width);
gaussian_kernel = exp(-x_vals.^2);
gaussian_kernel = gaussian_kernel / sum(gaussian_kernel); % Normalize

smoothed_rates = zeros(size(spike_raster));
for n = 1:num_neurons
    smoothed_rates(n, :) = conv(spike_raster(n, :), gaussian_kernel, 'same');
end

% Calculate Correlation Matrix of the smoothed rates
Corr_Matrix = corrcoef(smoothed_rates');

%% 6. Visualization
theme(figure('Color', 'w', 'Position', [100, 100, 1000, 700]),"light");

% --- Subplot 1: Spike Raster Plot ---
subplot(2, 2, [1, 2]); % Span top row
hold on;
for n = 1:num_neurons
    spike_times = time(logical(spike_raster(n,:)));
    % Plot vertical lines for spikes
    if ~isempty(spike_times)
        plot([spike_times; spike_times], ...
             [ones(size(spike_times))*n - 0.4; ones(size(spike_times))*n + 0.4], ...
             'k', 'LineWidth', 1.5);
    end
end
ylim([0.5, num_neurons + 0.5]);
xlim([0, T_total]);
ylabel('Neuron Index');
xlabel('Time (seconds)');
title('Spike Raster Plot: Network Activity (10Hz Drive)');
set(gca, 'YTick', 1:num_neurons);
grid on;

% --- Subplot 2: Structural Connectivity (Weights) ---
subplot(2, 2, 3);
imagesc(W);
colorbar;
colormap(gca, jet);
clim([-10 10]); % Set color limits for clarity
title({'Structural Connectivity', '(Synaptic Weights)'});
xlabel('Source Neuron (From)');
ylabel('Destination Neuron (To)');
axis square;
set(gca, 'XTick', 1:num_neurons, 'YTick', 1:num_neurons);

% Add text labels for Weights
for i = 1:num_neurons
    for j = 1:num_neurons
        val = W(i,j);
        % Choose text color based on background intensity (approximate)
        if abs(val) < 4
            tColor = 'k'; % Black text for middle/lighter colors
        else
            tColor = 'w'; % White text for dark blue/red
        end
        text(j, i, sprintf('%.1f', val), ...
            'HorizontalAlignment', 'center', ...
            'Color', tColor, 'FontWeight', 'bold');
    end
end

% --- Subplot 3: Functional Connectivity (Correlations) ---
subplot(2, 2, 4);
imagesc(Corr_Matrix);
colorbar;
colormap(gca, jet);
clim([-1 1]); % Correlation is always between -1 and 1
title({'Functional Connectivity', '(Spike Rate Correlation)'});
xlabel('Neuron Index');
ylabel('Neuron Index');
axis square;
set(gca, 'XTick', 1:num_neurons, 'YTick', 1:num_neurons);

% Add text labels for Correlations
for i = 1:num_neurons
    for j = 1:num_neurons
        val = Corr_Matrix(i,j);
        % Choose text color based on background
        if abs(val) < 0.4
            tColor = 'k';
        else
            tColor = 'w';
        end
        text(j, i, sprintf('%.2f', val), ...
            'HorizontalAlignment', 'center', ...
            'Color', tColor, 'FontWeight', 'bold');
    end
end

% Add a super title (annotation)
sgtitle('LIF Network Analysis: Structure & Function for Mixed Excitatory/Inhibiitory Network', 'FontSize', 14, 'FontWeight', 'bold');