
% Scaling Factor: this is required because the provided
% current value is too low to generate an action potential, the minimum
% value is 20nA so all provided input current variation are scaled by this
% proportion
Input_current_scaling_factor = 20;

% Given Parameters (using consistent units: ms, mV, MΩ, nA)
tau_m = 10;     % Membrane time constant (ms)
R = 1;          % Membrane resistance (MΩ) - Changed from 1000 to 1
V_rest = -65;   % Resting potential (mV)
V_th = -50;     % Spike threshold (mV)
V_reset = -70;  % Reset potential after spike (mV)
I_imp = 1;    % Constant current input as provided
I_inpc = I_imp * Input_current_scaling_factor; % Constant input current (nA)

T_ref = 5.0;    % Refractory period (ms)

mode = 'disease';

switch mode
    case 'Healthy'
        % Initialize parameters for the healthy mode
        V_th = -50;
        disp('Running simulation in Healthy mode...');
    case 'disease'
        % Initialize parameters for the disease mode
        V_th = -55; % Adjusted spike threshold for disease mode
        disp('Running simulation in Disease mode...');
end

% Time Parameters
T = 100;            % Total simulation time (ms)
dt = 0.01;          % Time step (ms)
time = 0:dt:T;      % Time vector
N = length(time);   % Number of time steps

% External current (Constant input for the entire simulation)
I_ext = I_inpc * ones(size(time)); % Corrected: constant current for 100 ms

% Initialize membrane potential
V = V_rest * ones(1, N);
spike_train = zeros(1, N); % Record spikes (1 for a spike, 0 otherwise)

% Refractory counter (measures time since last spike)
t_ref_count = 0; 
ref_steps = round(T_ref / dt); % Number of time steps in refractory period

% Simulation loop
for t = 2:N
    % 1. Check for Refractory Period
    if t_ref_count > 0
        V(t) = V_reset; % Potential is fixed at V_reset during refractory period
        t_ref_count = t_ref_count - 1;
        continue; % Skip integration, move to next time step
    end

    % 2. Sub-threshold Dynamics (Leaky Integrate)
    % Using the formula: dV/dt = (1/tau_m) * (-(V - V_rest) + R * I_ext)
    
    dVdt = (1 / tau_m) * (-(V(t-1) - V_rest) + R * I_ext(t));
    
    % Update membrane potential using Euler's method
    V(t) = V(t-1) + dt * dVdt;

    % 3. Firing Mechanism (Fire and Reset)
    if V(t) >= V_th
        % Spike!
        spike_train(t) = 1; 
        V(t) = V_reset;     % Reset potential
        t_ref_count = ref_steps; % Start refractory countdown
    end
end

% Plotting results
% figure;
theme(figure,"light");
plot(time, V, 'b', 'LineWidth', 2);
hold on;
% line([time(1) time(end)], [V_th V_th], 'LineStyle', '--', ...
%     'Color', 'r'); % Draw threshold
plot([0 T], [V_th V_th], 'r--', 'LineWidth', 1);

plot([0, T], [V_rest V_rest], 'k:');

title('Leaky Integrate-and-Fire Model')

if strcmpi(mode, 'healthy') == true
    subtitle(['Membrane Potential (V_m) for I = ' num2str(I_imp) ' nA ' ' & ' 'Current Scaling Factor = ' num2str(20)], ...
        "FontSize",10);
else
    subtitle(['Mimic of pathological condition at threshold ' num2str(V_th) 'mV'])
end


xlabel('Time (ms)');
ylabel('V(t) (mV)');
legend('V_m', 'Threshold V_{th}', 'Resting (V_{rest})', 'Location', 'SouthEast');
grid on;
axis([0 T V_reset - 5 V_th + 5]) %adjust y limit
box on;


% figure;
theme(figure,"light");
% Plot the spike train
spike_times = time(spike_train == 1); 

if ~isempty(spike_times)
    % If spikes occurred, plot them as stems
    stem(spike_times, ones(size(spike_times)), 'k', 'Marker', 'none', 'LineWidth', 2);
    disp('Spikes detected.');
else
    % If no spikes occurred, plot a flat line at zero to show the timescale
    plot(time, zeros(size(time)), 'k', 'LineWidth', 1);
    disp('No spikes detected (V_m never reached threshold).');
end

ylim([0 1.2]);
yticks([1]);
% yticklabels({'Spike'});
title('Spike Train (Output Firing Pattern)');

if strcmpi(mode, 'healthy') == true
    subtitle(['I = ' num2str(I_imp) ' nA ' ' & ' 'Scaling Factor = ' num2str(20)])
else
    subtitle(['Mimic of pathological condition at threshold ' num2str(V_th) 'mV'])
end
hold on;
scatter(spike_times, ones(size(spike_times)) * 1, 50, 'red', 'filled')
xlabel('Time (ms)');
ylabel('Spike Event','FontSize',14,'FontWeight','bold');
grid on;
box on;
