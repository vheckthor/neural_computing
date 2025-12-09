C_m = 1.0;          % Membrane Capacitance (uF/cm^2)
is_normal = false;
% Maximum Conductances (mS/cm^2)
gNa_bar = 120.0;    % Sodium
gK_bar = 36.0;      % Potassium
gL_bar = 0.3;       % Leak

% Reversal Potentials (mV)
ENa = 50.0;         % Sodium
EK = -77.0;         % Potassium
EL = -54.4;         % Leak

% --- 2. Time Parameters and Initialization ---
T_max = 20.0;       % Total simulation time (ms) - extended to 20ms to see full repolarization
dt = 0.01;          % Time step (ms)
time = 0:dt:T_max;
N_steps = length(time);

% External Current Pulse (uA/cm^2)
I_ext = zeros(1, N_steps);
I_pulse_amplitude = 10.0; % 10 uA/cm^2
I_pulse_start = 1.0; % ms
I_pulse_end = 2.0; % ms (1 ms duration)

% Apply current pulse
start_index = round(I_pulse_start / dt) + 1;
end_index = round(I_pulse_end / dt) + 1;
I_ext(start_index:end_index) = I_pulse_amplitude;

% Initialize state variables (V, m, h, n)
V = zeros(1, N_steps);
m = zeros(1, N_steps);
h = zeros(1, N_steps);
n = zeros(1, N_steps);

% Set initial conditions (resting state at -65 mV)
V(1) = -65.0;

% --- 3. Rate Functions (Alpha and Beta) ---
% These functions calculate the voltage-dependent transition rates
function val = alpha_m(V)
    if abs(V + 40.0) < 1e-6
        % Handle division by zero near V = -40 mV using the limit
        val = 1.0;
    else
        val = 0.1 * (40.0 + V) / (1.0 - exp(-(40.0 + V) / 10.0));
    end
end

function val = beta_m(V)
    val = 4.0 * exp(-(65.0 + V) / 18.0);
end

function val = alpha_h(V)
    val = 0.07 * exp(-(65.0 + V) / 20.0);
end

function val = beta_h(V)
    val = 1.0 / (1.0 + exp(-(35.0 + V) / 10.0));
end

function val = alpha_n(V)
    if abs(V + 55.0) < 1e-6
        % Handle division by zero near V = -55 mV using the limit
        val = 0.1; 
    else
        val = 0.01 * (55.0 + V) / (1.0 - exp(-(55.0 + V) / 10.0));
    end
end

function val = beta_n(V)
    val = 0.125 * exp(-(65.0 + V) / 80.0);
end

% Set initial gating variables to steady-state at V = -65 mV
m_inf = @(V) alpha_m(V) / (alpha_m(V) + beta_m(V));
h_inf = @(V) alpha_h(V) / (alpha_h(V) + beta_h(V));
n_inf = @(V) alpha_n(V) / (alpha_n(V) + beta_n(V));

V_init = V(1);
m(1) = m_inf(V_init);
h(1) = h_inf(V_init);
n(1) = n_inf(V_init);


% --- 4. Simulation Loop (Euler Integration) ---
for t = 1:N_steps-1

    % Current state
    Vt = V(t);
    mt = m(t);
    ht = h(t);
    nt = n(t);

    % Calculate alpha and beta rates for the current voltage
    am = alpha_m(Vt);
    bm = beta_m(Vt);
    ah = alpha_h(Vt);
    bh = beta_h(Vt);
    an = alpha_n(Vt);
    bn = beta_n(Vt);

    % --- Update Gating Variables (m, h, n) ---
    % Use the differential equation: dx/dt = alpha*(1-x) - beta*x
    dmdt = am * (1 - mt) - bm * mt;
    dhdt = ah * (1 - ht) - bh * ht;
    dndt = an * (1 - nt) - bn * nt;

    m(t+1) = mt + dt * dmdt;
    h(t+1) = ht + dt * dhdt;
    n(t+1) = nt + dt * dndt;

    % --- Calculate Currents ---
    INa = gNa_bar * (m(t+1)^3) * h(t+1) * (Vt - ENa);
    IK = gK_bar * (n(t+1)^4) * (Vt - EK);
    IL = gL_bar * (Vt - EL);

    % --- Update Membrane Potential (V) ---
    % C_m * dV/dt = I_ext - (INa + IK + IL)
    dVdt = (I_ext(t) - INa - IK - IL) / C_m;

    V(t+1) = Vt + dt * dVdt;
end

% --- 5. Plotting Results ---

% Figure 1: Membrane Potential
theme(figure, "light")
plot(time, V, 'LineWidth', 2, 'Color', 'b');
hold on;
% Plot the reversal potentials for Sodium and Potassium

plot(time, ENa * ones(size(time)), '--', 'LineWidth', ...
    2, 'Color', 'g'); % sodium reversal line
text(T_max * 0.2, ENa - 4, 'Sodium reversal', 'HorizontalAlignment', 'right', ...
    'VerticalAlignment', 'bottom', 'FontSize', 10);

plot(time, EK * ones(size(time)), '--', 'LineWidth', 2, ...
    'Color', 'r'); % potassium reversal line
text(T_max * 0.2, EK + 4.5, 'Potassium reversal', 'HorizontalAlignment', ...
    'right', 'VerticalAlignment', 'top', 'FontSize', 10);
if is_normal
    % Annotation of the m, h and n gating variables on the H & H plot
    annotation("arrow", [0.365 0.365], [0.3415 0.2823]);
    annotation("arrow", [0.2824 0.2824], [0.8097 0.8503]);
    annotation("arrow", [0.4256 0.4256], [0.1461 0.1955]);
    annotation("arrow", [0.4102 0.4102], [0.1962 0.1453]);
    annotation("arrow", [0.2565 0.2555], [0.8512 0.8141]);
    annotation("textarrow", [0.2305 0.2305], [0.3725 0.4303], "String", "");
    annotation("textbox", [0.4256 0.1507 0.0285 0.04383], "String", "h", "LineStyle", "none");
    annotation("textbox", [0.3948 0.1593 0.0285 0.04383], "String", "n", "LineStyle", "none");
    annotation("textbox", [0.3641 0.296 0.0317 0.04383], "String", "m", "LineStyle", "none");
    annotation("textbox", [0.2104 0.3773 0.0317 0.04383], "String", "m", "LineStyle", "none");
    annotation("textbox", [0.2834 0.8116 0.0285 0.04383], "String", "n", "LineStyle", "none");
    annotation("textbox", [0.2402 0.8183 0.006724 0.04398], "String", "h", "LineStyle", "none");
     
    legend(["V(t)", "EK", "ENa", "I_{ext}"], "Location", "none", "Position", [0.8296 0.6952 0.0720, 0.1095]);
    hText = findobj(gcf,"Type","text");
    hText(2).Position = [2.6127,45.4093,0];
else
    subtitle('At 50% Sodium Reversal Potentials')
    disp('running mimic channelopathies')
end


plot(time, I_ext, '--', 'LineWidth', 1, 'Color','b');
title('Hodgkin-Huxley: Membrane Potential (V) and Input Current');
xlabel('Time (ms)');
ylabel('Membrane Potential (mV) / Current Pulse (uA/cm^2)');
legend('V(t)', 'EK', 'ENa', 'I_{ext}', 'Location', 'NorthEast');
grid on;
box on;


% Figure 2: Gating Variables
theme(figure, "light")
plot(time, m,':', 'LineWidth', 2, 'Color', 'r');
hold on;
plot(time, h, '--', 'LineWidth', 2, 'Color', 'b');
plot(time, n, 'LineWidth', 2, 'Color', 'g');
title('Hodgkin-Huxley: Gating Variables');
subtitle('At 50% Sodium Reversal Potentials')
xlabel('Time (ms)');
ylabel('Gating Variable Value (0 to 1)');
legend('m (Na Activation)', 'h (Na Inactivation)', 'n (K Activation)', 'Location', 'NorthEast');
grid on;
box on;

