% =========================================================================
% SCRIPT: Cable Equation Simulation for Passive Dendrite
% METHOD: Implicit Euler (Backward Euler) Finite Difference Method
%
% DESCRIPTION:
% This script models the propagation of voltage along a cylindrical dendrite
% in response to a current pulse. It solves the Cable Equation:
%
%   tau * dV/dt = lambda^2 * d^2V/dx^2 - V
%
% The code uses the Implicit Euler method, which requires solving a system 
% of linear equations (A * V_new = V_old) at each time step. This method 
% is totally stable.
% =========================================================================

clear; clc; close all;

%% 1. SETUP & PARAMETERS

% --- Geometric Parameters ---
L_um = 500;             % [microns (μm)] Total length of the dendrite cylinder
d_um = 2;               % [microns (μm)] Diameter of the dendrite

% --- Electrical Parameters ---
Ra = 150;               % [Ohm*cm]   Axial Resistivity (Resistance of internal cytoplasm)
Rm = 10000;             % [Ohm*cm^2] Specific Membrane Resistance (Insulation quality)
Cm_per_area = 1e-6;     % [F/cm^2]   Specific Membrane Capacitance (1 uF/cm^2)

% --- Unit Conversions (Standardizing to cm, Seconds, Ohms, Farads) ---
L = L_um * 1e-4;        % [cm] Convert length from microns to centimeters
d = d_um * 1e-4;        % [cm] Convert diameter from microns to centimeters
% Note: Radius r = d/2 
r = d/2
% --- Derived Cable Constants ---
% tau (Time Constant): The time it takes for V to decay to 37% of initial value
tau = Rm * Cm_per_area; % [Seconds] (Ohm*cm^2 * F/cm^2 = Ohm*F = Seconds)

% lambda (Length Constant): The distance V travels before decaying to 37%
lambda = sqrt((r * Rm)/(4 * Ra)); % [cm]

% --- Discretization Area ---
% Surface area of one cylindrical segment (Circumference * Length of segment)
% Note: L/100 assumes N=50 later (L/N). 
segment_area = (pi * r) * (L/50); % [cm^2] 
C_segment = Cm_per_area * segment_area; % [Farads] Absolute capacitance of one segment

% --- Grid Setup (Space and Time) ---
N = 50;                 % [Unitless] Number of spatial compartments (segments)
dx = L/N;               % [cm] Length of one compartment
dt = 0.025e-3;          % [Seconds] Time step size (0.025 ms)
T_end = 20e-3;          % [Seconds] Total duration of simulation (20 ms)
steps = T_end/dt;       % [Unitless] Total number of time iterations

% --- Stimulus Definition ---
% We inject current into the first compartment for a brief duration
I_inj = zeros(steps, 1);
pulse_duration_steps = round(1e-3/dt); % Number of steps for 1 ms duration
I_inj(2:pulse_duration_steps) = 0.5e-9; % [Amps] Inject 0.5 nA (0.5e-9 A)

% --- Matrix Setup (Implicit Euler Solver) ---
% We solve the linear system: M * V(t+1) = V(t) + Input
% The matrix 'A' represents the diffusion and leakage terms.

% alpha: The diffusion number (dimensionless factor derived from lambda, dt, dx)
alpha = (lambda^2 * dt)/(tau * dx^2);

% decay: The membrane leakage factor (dimensionless factor derived from dt, tau)
decay = dt/tau;

% Constructing the Tridiagonal Matrix A
% Main diagonal elements: 1 + 2*alpha + decay
main = (1 + 2*alpha + decay) * ones(N,1);
% Off-diagonal elements: -alpha (represents flow to/from neighbors)
off = -alpha * ones(N,1);

% Boundary Conditions: Sealed Ends (Neumann Boundary Condition)
% Current cannot flow out of the ends of the cylinder into the void.
% Therefore, the end nodes only lose current to *one* neighbor, not two.
main(1) = 1 + alpha + decay; 
main(N) = 1 + alpha + decay; 

% Assemble the sparse matrix
A = spdiags([off main off], -1:1, N, N);


%% 2. SIMULATION

V = zeros(N, 1);  % [Volts] Current voltage vector (initialized to 0V rest)

% V_full stores the history for plotting
% Rows = Time steps, Columns = Spatial segments
V_full = zeros(steps, N); 

for t = 1:steps
    % Create Right-Hand Side (RHS) vector based on previous voltage
    RHS = V;
    
    % Add Current Injection source term to the first compartment (Node 1)
    % Voltage change dV = I * dt / C
    RHS(1) = RHS(1) + (I_inj(t) * dt) / C_segment;
    
    % Solve the linear system A * V_new = RHS
    % The backslash operator (\) effectively multiplies by inverse of A
    V = A \ RHS;
    
    % Store the result for this time step
    V_full(t, :) = V;
end


%% 3. VISUALIZATION

% Prepare axes vectors for plotting (converting back to convenient units)
x_axis = linspace(0, L_um, N);           % [microns] Distance vector
t_axis = linspace(0, T_end*1000, steps); % [ms] Time vector

% --- FIGURE 1: Space-Time Heatmap ---
% Visualizes voltage intensity across the cable over time
theme(figure('Position', [100, 100, 800, 400], 'Color', 'w'), "light");
[X, T_grid] = meshgrid(x_axis, t_axis);
imagesc(x_axis, t_axis, V_full * 1000); % [mV] Convert V to mV for display
colormap(jet);
c = colorbar;
ylabel(c, 'Voltage (mV)', 'FontSize', 12);
set(gca, 'YDir', 'normal'); % Flip Y-axis so Time=0 is at the bottom
xlabel('Distance along Dendrite (μm)', 'FontSize', 12);
ylabel('Time (ms)', 'FontSize', 12);
title('Cable Theory: Voltage spread over Time and Space at half Rm', ...
    'FontSize', 14);
subtitle('A myelinated dendrite with 10x scaled down of Cm')

% --- FIGURE 2: 3D Surface Plot ---
% Visualizes the "Voltage Landscape" to see decay in both space and time
theme(figure('Position', [100, 600, 800, 600], 'Color', 'w'), "light");
surf(X, T_grid, V_full * 1000, 'EdgeColor', 'none'); 
xlabel('Distance (μm)', 'FontSize', 12);
ylabel('Time (ms)', 'FontSize', 12);
zlabel('Voltage (mV)', 'FontSize', 12);
title('3D Landscape of Dendritic Signaling Cable Theory', ...
    'FontSize', 14);
subtitle('A myelinated dendrite with 10x scaled down of Cm')

% A 3D Plot of the Cable Equation
colormap(parula);
shading interp;    % Interpolate colors for smooth surface
lighting gouraud;  % Gouraud lighting for realistic shadows
camlight;          % Add a light source
view(-30, 45);     % Set Azimuth and Elevation for best viewing angle
grid on;