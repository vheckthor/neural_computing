clear; clc; close all;

%% 1. Parameters
T_total = 1000;         % Total simulation time (ms)
dt = 0.5;               % Time step (ms)
time = 0:dt:T_total;    % Time vector

% Synapse parameters
tau_ca = 20;            % Calcium decay time constant (ms)
theta = 0.6;            % Calcium threshold for LTP
learning_rate = 0.05;   % How fast weight increases (alpha)
w_max = 2.0;            % Maximum synaptic weight (saturation)

% Initialize variables
w = zeros(size(time));  % Synaptic Weight vector
ca = zeros(size(time)); % Calcium concentration vector
spikes = zeros(size(time)); 

% Initial conditions
w(1) = 1.0;             % Start with a weight of 1
ca(1) = 0;

%% 2. Generate Presynaptic Stimulation (The "Burst")
% We create a high-frequency burst of spikes between 200ms and 400ms.
% Probability of spiking is high during this window.
burst_start = 200;
burst_end = 400;
freq_prob = 0.2; % Probability of spike per step during burst

for i = 1:length(time)
    if time(i) > burst_start && time(i) < burst_end
        if rand() < freq_prob
            spikes(i) = 1;
        end
    end
end

%% 3. Simulation Loop (Euler Method)
for t = 1:length(time)-1
    
    % --- Update Calcium (Leaky Integrator) ---
    % dCa/dt = -Ca/tau + Spike_Input
    % If a spike occurs, Calcium jumps up. Otherwise, it decays.
    if spikes(t) == 1
        spike_input = 1; 
    else
        spike_input = 0;
    end
    
    dCa = (-ca(t)/tau_ca) * dt + spike_input;
    ca(t+1) = ca(t) + dCa;
    
    % --- Update Weight (LTP Rule) ---
    % dw/dt = learning_rate * (Ca - theta) IF Ca > theta
    if ca(t+1) > theta
        % Calculate potential increase based on how far past threshold we are
        dW = learning_rate * (ca(t+1) - theta) * dt;
        w(t+1) = w(t) + dW;
    else
        % If Calcium is below threshold, weight remains constant
        w(t+1) = w(t);
    end
    
    % Hard cap on weight (saturation)
    if w(t+1) > w_max
        w(t+1) = w_max;
    end
end

%% 4. Visualization
theme(figure('Color', 'w', 'Position', [100, 100, 800, 600]), 'light');

% Subplot 1: Presynaptic Spikes
subplot(3,1,1);
bar(time, spikes, 'k', 'BarWidth', 1);
title('1. Presynaptic Stimulation (High Frequency Burst)');
ylabel('Spikes');
axis([0 T_total 0 1.2]);
grid on;

% Subplot 2: Calcium Concentration
subplot(3,1,2);
plot(time, ca, 'b', 'LineWidth', 2); hold on;
yline(theta, 'r--', 'Threshold (\theta)', 'LineWidth', 1.5);
title('2. Postsynaptic Calcium Concentration');
ylabel('[Ca^{2+}]');
legend('Calcium Trace', 'LTP Threshold');
grid on;
axis([0 T_total 0 max(ca)*1.2]);

% Subplot 3: Synaptic Weight
subplot(3,1,3);
plot(time, w, 'g', 'LineWidth', 3);
title('3. Synaptic Weight Change (LTP)');
xlabel('Time (ms)');
ylabel('Weight (w)');
grid on;
axis([0 T_total 0.8 w_max*1.1]);

sgtitle('Simple Calcium-Based Long-Term Potentiation (LTP) Model');